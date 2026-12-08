"""In-memory ecosystem interop tests: gdft.units, TREXIO/Molden, i-PI socket driver, and PLUMED hook."""

from __future__ import annotations

import socket
import struct
import threading
from typing import Any

import gdft
import numpy as np
import pytest
from gdft import dft, interop, scf, units
from gdft.errors import GDFTValidationError

_H2O_ATOM = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
_C6H6_ATOM = (
    "C  1.396  0.000  0.0; "
    "C  0.698  1.209  0.0; "
    "C -0.698  1.209  0.0; "
    "C -1.396  0.000  0.0; "
    "C -0.698 -1.209  0.0; "
    "C  0.698 -1.209  0.0; "
    "H  2.479  0.000  0.0; "
    "H  1.240  2.147  0.0; "
    "H -1.240  2.147  0.0; "
    "H -2.479  0.000  0.0; "
    "H -1.240 -2.147  0.0; "
    "H  1.240 -2.147  0.0"
)


def _h2o_mol(
    basis: str = "sto-3g", *, cart: bool = False, charge: int = 0, spin: int = 0
) -> gdft.gto.Mole:
    return gdft.M(atom=_H2O_ATOM, basis=basis, cart=cart, charge=charge, spin=spin)


def _c6h6_mol(basis: str = "sto-3g") -> gdft.gto.Mole:
    return gdft.M(atom=_C6H6_ATOM, basis=basis)


# 1. gdft.units: CODATA constants + pint & fallback round-trip < 1e-14


def test_units_codata_roundtrip() -> None:
    # Consistency with internal C-bridge constants
    assert units.BOHR == pytest.approx(1.0 / units.BOHR_PER_ANG, rel=1e-15)
    assert units.HARTREE_EV == pytest.approx(27.211386245988, rel=1e-14)
    assert units.SPEED_LIGHT_AU == pytest.approx(137.035999084, rel=1e-12)
    assert units.AU_FS > 0.0 and units.AU_GPA > 0.0 and units.AU_DEBYE > 0.0
    assert units.AU_KELVIN > 0.0 and units.AU_MHZ > 0.0

    all_units = (
        # Length
        "bohr",
        "angstrom",
        "nm",
        "pm",
        "m",
        # Energy
        "hartree",
        "eV",
        "kcal/mol",
        "kJ/mol",
        "cm^-1",
        "J",
        # Force
        "hartree/bohr",
        "eV/angstrom",
        "kcal/(mol*angstrom)",
        "kJ/(mol*nm)",
        "N",
        "nN",
        # Stress / pressure
        "hartree/bohr^3",
        "GPa",
        "Pa",
        "bar",
        "atm",
        "eV/angstrom^3",
        # Frequency / hyperfine
        "MHz",
        "GHz",
        "THz",
        "Hz",
        # Dipole
        "au_dipole",
        "debye",
        "C*m",
        # Time
        "au_time",
        "fs",
        "ps",
        "s",
        # Temperature
        "au_temp",
        "K",
        "kelvin",
        # Mass
        "me",
        "amu",
        "Da",
    )
    x = 1.7320508075688772
    arr = np.array([-2.5, 0.125, 4.75], dtype=np.float64)
    for u in all_units:
        y = units.to_au(units.from_au(x, u), u)
        assert abs(y - x) / abs(x) < 1e-14, f"scalar roundtrip failed for {u}"
        arr_rt = units.to_au(units.from_au(arr, u), u)
        assert isinstance(arr_rt, np.ndarray)
        np.testing.assert_allclose(arr_rt, arr, rtol=1e-14, atol=1e-15)


def test_units_pint_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    if units.has_pint():
        for u in (
            "angstrom",
            "eV",
            "kcal/mol",
            "cm^-1",
            "eV/angstrom",
            "GPa",
            "MHz",
            "debye",
            "fs",
            "K",
        ):
            q = units.from_au(2.5, u, as_quantity=True)
            assert hasattr(q, "magnitude") and hasattr(q, "units")
            back = units.to_au(q)
            assert abs(back - 2.5) / 2.5 < 1e-14, f"pint roundtrip failed for {u}"
        q_arr = units.quantity(np.array([1.0, 2.0]), "angstrom")
        np.testing.assert_allclose(
            units.to_au(q_arr), np.array([1.0, 2.0]) / units.BOHR, rtol=1e-14
        )

    # Verify clean fallback when pint is unavailable
    monkeypatch.setattr(units, "_PINT_CHECKED", True)
    monkeypatch.setattr(units, "_PINT_UREG", None)
    assert units.has_pint() is False
    q_fb = units.quantity(1.0, "angstrom")
    assert isinstance(q_fb, units.Quantity)
    assert units.to_au(q_fb) == pytest.approx(units.BOHR_PER_ANG, rel=1e-14)
    q_nm = q_fb.to("nm")
    assert q_nm.magnitude == pytest.approx(0.1, rel=1e-14)
    with pytest.raises(ValueError):
        units.to_au(1.0, "not_a_real_unit_xyz")


# 2. TREXIO (text & HDF5) and Molden export/import on H2O and C6H6


@pytest.mark.parametrize(
    ("mol_fn", "basis", "cart"),
    [
        (_h2o_mol, "def2-svp", False),
        (_h2o_mol, "6-31g*", True),
        (_c6h6_mol, "sto-3g", False),
    ],
)
def test_trexio_text_and_hdf5_roundtrip(mol_fn: Any, basis: str, cart: bool) -> None:
    mol = mol_fn(basis, cart=cart) if mol_fn is _h2o_mol else mol_fn(basis)
    mf = scf.RHF(mol, nthreads=2).run()
    assert mf.converged

    dm_ref = mf.make_rdm1()
    ovlp_ref = mol.intor("int1e_ovlp")
    nelec = float(mol.nelectron)

    # Strictly in-memory TREXIO text roundtrip
    txt = interop.to_trexio(mf, include_integrals=True)
    assert (
        "[nucleus]" in txt
        and "[basis]" in txt
        and "[mo]" in txt
        and "[ao_1e_int]" in txt
    )
    res = interop.from_trexio(txt)
    assert res["e_tot"] == pytest.approx(mf.e_tot, abs=1e-13)
    assert res["nelec"] == mol.nelectron
    np.testing.assert_allclose(res["mo_coeff"], mf.mo_coeff, atol=1e-13)
    np.testing.assert_allclose(res["mo_energy"], mf.mo_energy, atol=1e-13)
    np.testing.assert_allclose(res["mo_occ"], mf.mo_occ, atol=1e-13)
    np.testing.assert_allclose(res["dm"], dm_ref, atol=1e-13)
    np.testing.assert_allclose(res["overlap"], ovlp_ref, atol=1e-13)
    assert float(np.einsum("ij,ji->", res["dm"], res["overlap"])) == pytest.approx(
        nelec, abs=1e-12
    )
    # Reconstructed Mole reproduces exact overlap and electron count
    s_rec = res["mol"].intor("int1e_ovlp")
    np.testing.assert_allclose(s_rec, ovlp_ref, atol=1e-12)
    assert float(np.einsum("ij,ji->", res["dm"], s_rec)) == pytest.approx(
        nelec, abs=1e-12
    )

    # Strictly in-memory TREXIO HDF5 roundtrip
    h5_bytes = interop.to_trexio_hdf5(mf, include_integrals=True)
    assert isinstance(h5_bytes, bytes) and len(h5_bytes) > 0
    res_h5 = interop.from_trexio_hdf5(h5_bytes)
    assert res_h5["e_tot"] == pytest.approx(mf.e_tot, abs=1e-13)
    np.testing.assert_allclose(res_h5["mo_coeff"], mf.mo_coeff, atol=1e-13)
    np.testing.assert_allclose(res_h5["dm"], dm_ref, atol=1e-13)
    assert float(
        np.einsum("ij,ji->", res_h5["dm"], res_h5["overlap"])
    ) == pytest.approx(nelec, abs=1e-12)


@pytest.mark.parametrize(
    ("mol_fn", "basis", "cart", "tag"),
    [
        (_h2o_mol, "def2-svp", False, "[5D]"),
        (_h2o_mol, "6-31g*", True, "[6D]"),
        (_c6h6_mol, "sto-3g", False, "[5D]"),
    ],
)
def test_molden_roundtrip_spherical_and_cartesian(
    mol_fn: Any, basis: str, cart: bool, tag: str
) -> None:
    mol = mol_fn(basis, cart=cart) if mol_fn is _h2o_mol else mol_fn(basis)
    mf = dft.RKS(mol, xc="pbe", nthreads=2).run()
    assert mf.converged

    molden_txt = interop.to_molden(mf)
    assert "[Molden Format]" in molden_txt
    assert "[Atoms] AU" in molden_txt
    assert "[GTO]" in molden_txt
    assert "[MO]" in molden_txt
    assert tag in molden_txt

    parsed = interop.from_molden(molden_txt)
    assert parsed["cart"] is cart
    assert parsed["unrestricted"] is False
    np.testing.assert_allclose(
        parsed["coords_bohr"], mol.atom_coords(unit="Bohr"), atol=1e-12
    )
    np.testing.assert_allclose(parsed["mo_coeff"], mf.mo_coeff, atol=1e-12)
    np.testing.assert_allclose(parsed["mo_energy"], mf.mo_energy, atol=1e-12)
    np.testing.assert_allclose(parsed["mo_occ"], mf.mo_occ, atol=1e-12)

    ovlp = mol.intor("int1e_ovlp")
    tr_ds = float(np.einsum("ij,ji->", parsed["dm"], ovlp))
    assert tr_ds == pytest.approx(float(mol.nelectron), abs=1e-12)


def test_unrestricted_trexio_and_molden_roundtrip() -> None:
    mol = _h2o_mol("sto-3g", charge=1, spin=1)
    mf = scf.UHF(mol, nthreads=2).run()
    assert mf.converged
    ovlp = mol.intor("int1e_ovlp")

    # TREXIO unrestricted
    rt = interop.from_trexio(interop.to_trexio(mf))
    assert rt["mo_coeff"].shape == mf.mo_coeff.shape
    np.testing.assert_allclose(rt["mo_coeff"], mf.mo_coeff, atol=1e-12)
    dm_tot = rt["dm"][0] + rt["dm"][1]
    assert float(np.einsum("ij,ji->", dm_tot, ovlp)) == pytest.approx(
        float(mol.nelectron), abs=1e-12
    )

    # Molden unrestricted
    pm = interop.from_molden(interop.to_molden(mf))
    assert pm["unrestricted"] is True
    np.testing.assert_allclose(pm["mo_coeff"], mf.mo_coeff, atol=1e-12)
    dm_m = pm["dm"][0] + pm["dm"][1]
    assert float(np.einsum("ij,ji->", dm_m, ovlp)) == pytest.approx(
        float(mol.nelectron), abs=1e-12
    )


# 3. PLUMED C-ABI hook + analytic CV/bias FD verification


def _fd_bias_force(
    hook: interop.PlumedHook, coords: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    grad = np.zeros_like(coords, dtype=np.float64)
    for i in range(coords.shape[0]):
        for a in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[i, a] += eps
            cm[i, a] -= eps
            ep, _ = hook.bias(cp)
            em, _ = hook.bias(cm)
            grad[i, a] = (ep - em) / (2.0 * eps)
    return -grad


def test_plumed_hook_bias_forces_vs_fd() -> None:
    mol = _h2o_mol("sto-3g")
    coords = mol.atom_coords(unit="Bohr")

    # Distance restraint + metadynamics hills
    h_dist = interop.PlumedHook(
        natm=mol.natm,
        cv="distance",
        atoms=(0, 1),
        restraint=(1.9, 0.25),
        hills=[(1.82, 0.02, 0.15), (1.75, 0.015, 0.20)],
    )
    assert h_dist.has_c_abi is False
    e_b, f_b = h_dist.bias(coords)
    assert e_b > 0.0
    np.testing.assert_allclose(
        f_b, _fd_bias_force(h_dist, coords), atol=1e-10, rtol=1e-10
    )

    # Angle restraint + hill
    h_ang = interop.PlumedHook(
        natm=mol.natm,
        cv="angle",
        atoms=(1, 0, 2),
        restraint=(1.75, 0.4),
        hills=[(1.80, 0.01, 0.12)],
    )
    _, f_ang = h_ang.bias(coords)
    np.testing.assert_allclose(
        f_ang, _fd_bias_force(h_ang, coords), atol=1e-10, rtol=1e-10
    )

    # Coordination number CV + restraint
    h_cn = interop.PlumedHook(
        natm=mol.natm,
        cv="coordination",
        atoms=(0, 1),
        cv_params={"r0": 2.2, "nn": 6, "mm": 12},
        restraint=(0.75, 0.3),
    )
    _, f_cn = h_cn.bias(coords)
    np.testing.assert_allclose(
        f_cn, _fd_bias_force(h_cn, coords), atol=1e-10, rtol=1e-10
    )

    # Automatic hill deposition
    h_meta = interop.PlumedHook(
        cv="distance", atoms=(0, 1), metad_pace=2, metad_height=0.01, metad_sigma=0.2
    )
    assert len(h_meta.hills) == 0
    h_meta.bias(coords, step=1)
    assert len(h_meta.hills) == 0
    h_meta.bias(coords, step=2)
    assert len(h_meta.hills) == 1

    # Full QM + PLUMED composition: F_tot = F_qm - dV_bias/dR vs FD of E_tot
    mf = scf.RHF(mol, nthreads=2).run()
    f_qm = -mf.nuc_grad_method().kernel()
    e_tot, f_tot, e_bias = h_dist.apply(coords, mf.e_tot, f_qm)
    assert e_tot == pytest.approx(mf.e_tot + e_bias, abs=1e-14)
    np.testing.assert_allclose(f_tot, f_qm + f_b, atol=1e-14)

    # Check component (1, 1) against FD of E_qm + V_bias
    eps = 1e-4
    cp = coords.copy()
    cm = coords.copy()
    cp[1, 1] += eps
    cm[1, 1] -= eps
    ep = (
        scf.RHF(_h2o_mol("sto-3g").set_geom_(cp, unit="Bohr"), nthreads=2).run().e_tot
        + h_dist.bias(cp)[0]
    )
    em = (
        scf.RHF(_h2o_mol("sto-3g").set_geom_(cm, unit="Bohr"), nthreads=2).run().e_tot
        + h_dist.bias(cm)[0]
    )
    assert f_tot[1, 1] == pytest.approx(-(ep - em) / (2.0 * eps), abs=1e-6)


# 4. Zero-overhead i-PI socket protocol driver over in-memory socketpair


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        assert chunk, "unexpected EOF in mock i-PI server"
        buf.extend(chunk)
    return bytes(buf)


def test_ipi_socket_driver_h2o_end_to_end() -> None:
    mol = _h2o_mol("sto-3g")
    base_coords = mol.atom_coords(unit="Bohr")
    geoms = [
        base_coords.copy(),
        base_coords
        + np.array([[0.0, 0.0, 0.02], [0.0, 0.03, -0.01], [0.0, -0.03, -0.01]]),
    ]
    cell = np.diag([20.0, 20.0, 20.0])
    icell = np.linalg.inv(cell)

    plumed = interop.PlumedHook(
        natm=3, cv="distance", atoms=(0, 1), restraint=(1.85, 0.15)
    )

    srv_sock, cli_sock = socket.socketpair()
    client = interop.IPIClient(
        mol=mol, xc=None, sock=cli_sock, plumed=plumed, nthreads=2, need_init=True
    )

    client_err: list[BaseException] = []

    def _run_client() -> None:
        try:
            client.run()
        except (
            RuntimeError,
            ValueError,
            OSError,
            EOFError,
            AssertionError,
        ) as exc:  # pragma: no cover
            client_err.append(exc)

    th = threading.Thread(target=_run_client, daemon=True)
    th.start()

    try:
        # 1. Handshake STATUS -> NEEDINIT -> INIT -> STATUS -> READY
        srv_sock.sendall(b"STATUS      ")
        assert _recv_exact(srv_sock, 12) == b"NEEDINIT    "
        init_msg = b"gdft-bead-0"
        srv_sock.sendall(
            b"INIT        " + struct.pack("<ii", 0, len(init_msg)) + init_msg
        )
        srv_sock.sendall(b"STATUS      ")
        assert _recv_exact(srv_sock, 12) == b"READY       "

        # 2. Evaluate both displaced H2O geometries over binary wire protocol
        for xyz in geoms:
            srv_sock.sendall(
                b"POSDATA     "
                + np.ascontiguousarray(cell.T, dtype="<f8").tobytes()
                + np.ascontiguousarray(icell.T, dtype="<f8").tobytes()
                + struct.pack("<i", xyz.shape[0])
                + np.ascontiguousarray(xyz, dtype="<f8").tobytes()
            )
            srv_sock.sendall(b"STATUS      ")
            assert _recv_exact(srv_sock, 12) == b"HAVEDATA    "
            srv_sock.sendall(b"GETFORCE    ")
            assert _recv_exact(srv_sock, 12) == b"FORCEREADY  "
            e_recv = struct.unpack("<d", _recv_exact(srv_sock, 8))[0]
            natm_recv = struct.unpack("<i", _recv_exact(srv_sock, 4))[0]
            assert natm_recv == 3
            f_recv = np.frombuffer(
                _recv_exact(srv_sock, 24 * natm_recv), dtype="<f8"
            ).reshape(natm_recv, 3)
            vir_recv = (
                np.frombuffer(_recv_exact(srv_sock, 72), dtype="<f8").reshape(3, 3).T
            )
            n_extra = struct.unpack("<i", _recv_exact(srv_sock, 4))[0]
            _extra = _recv_exact(srv_sock, n_extra) if n_extra > 0 else b""

            # Oracle comparison against direct gdft RHF + analytic grad + PLUMED bias
            m_ref = _h2o_mol("sto-3g").set_geom_(xyz, unit="Bohr")
            mf_ref = scf.RHF(m_ref, nthreads=2).run()
            f_qm_ref = -mf_ref.nuc_grad_method().kernel()
            e_exp, f_exp, _ = plumed.apply(xyz, mf_ref.e_tot, f_qm_ref)
            assert e_recv == pytest.approx(e_exp, abs=1e-12)
            np.testing.assert_allclose(f_recv, f_exp, atol=1e-12)
            np.testing.assert_allclose(vir_recv, np.zeros((3, 3)), atol=1e-14)

        srv_sock.sendall(b"EXIT        ")
    finally:
        srv_sock.close()
        th.join(timeout=15.0)
        cli_sock.close()

    assert not client_err, f"IPIClient raised: {client_err[0]!r}"
    assert client.n_evals == len(geoms)
    assert client.init_info == b"gdft-bead-0"


def test_ecosystem_validation_errors() -> None:
    with pytest.raises(GDFTValidationError):
        interop.from_molden("not molden")
    with pytest.raises(GDFTValidationError):
        interop.from_trexio("not trexio")
    with pytest.raises(GDFTValidationError):
        interop.IPIClient()
    with pytest.raises(GDFTValidationError):
        interop.PlumedHook(cv="distance", atoms=(0,)).evaluate_cv(np.zeros((2, 3)))
