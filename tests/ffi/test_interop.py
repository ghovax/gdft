"""Strictly in-memory tests for gdft.interop across the Python scientific ecosystem."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from typing import Any

import gdft
import numpy as np
import pytest
from gdft import dft, g16, hessian, interop, scf
from gdft._bridge import ANG_PER_BOHR, BOHR_PER_ANG, HARTREE_TO_EV
from gdft.errors import GDFTValidationError

_H2O_ATOM = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
_H2_ATOM = "H 0 0 0; H 0 0 0.85"


def _h2o_mol(basis: str = "sto-3g") -> gdft.gto.Mole:
    return gdft.M(atom=_H2O_ATOM, basis=basis, charge=0, spin=0)


# ---------------------------------------------------------------------------
# 1. ASE (real ase.Atoms + GDFTCalculator)
# ---------------------------------------------------------------------------


def test_ase_roundtrip_and_calculator() -> None:
    from ase import Atoms

    mol = gdft.M(atom=_H2O_ATOM, basis="sto-3g", charge=0, spin=0)
    atoms = interop.to_ase(mol)
    assert isinstance(atoms, Atoms)
    assert atoms.get_chemical_symbols() == ["O", "H", "H"]
    np.testing.assert_allclose(
        atoms.get_positions(), mol.atom_coords(unit="Angstrom"), atol=1e-12
    )

    mol2 = interop.from_ase(atoms, basis="sto-3g")
    assert mol2.natm == 3
    assert mol2.charge == 0
    assert mol2.spin == 0
    np.testing.assert_allclose(
        mol2.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"), atol=1e-12
    )

    # Charged, spin-polarized, periodic ASE Atoms
    periodic = Atoms(
        symbols=["H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=[True, True, True],
    )
    periodic.set_initial_charges([0.5, 0.5])
    periodic.set_initial_magnetic_moments([0.5, 0.5])
    pmol = interop.from_ase(periodic, basis="sto-3g")
    assert pmol.charge == 1
    assert pmol.spin == 1
    assert pmol.lattice is not None
    np.testing.assert_allclose(
        pmol.lattice, np.diag([10.0, 10.0, 10.0]) * BOHR_PER_ANG, atol=1e-12
    )
    p_back = interop.to_ase(pmol)
    assert list(p_back.get_pbc()) == [True, True, True]
    np.testing.assert_allclose(
        np.asarray(p_back.get_cell()), np.diag([10.0, 10.0, 10.0]), atol=1e-12
    )

    # Calculator energy + forces
    calc = interop.ase_calculator(xc="pbe", basis="sto-3g", nthreads=2)
    atoms.calc = calc
    e_ev = atoms.get_potential_energy()
    forces = atoms.get_forces()
    mf = dft.RKS(mol, xc="pbe", nthreads=2).run()
    grad_au = mf.nuc_grad_method().kernel()
    np.testing.assert_allclose(e_ev, mf.e_tot * HARTREE_TO_EV, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        forces, -grad_au * (HARTREE_TO_EV / ANG_PER_BOHR), rtol=0, atol=1e-8
    )


# ---------------------------------------------------------------------------
# 2. PySCF (real pyscf.gto.Mole)
# ---------------------------------------------------------------------------


def test_pyscf_roundtrip() -> None:
    from pyscf import gto as pyscf_gto

    mol = gdft.M(
        atom=_H2O_ATOM, basis="sto-3g", charge=0, spin=0, cart=True, symmetry=False
    )
    pmol = interop.to_pyscf(mol)
    assert isinstance(pmol, pyscf_gto.Mole)
    assert pmol.natm == 3
    assert pmol.cart is True
    np.testing.assert_allclose(
        pmol.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"), atol=1e-12
    )

    mol_back = interop.from_pyscf(pmol)
    assert mol_back.natm == 3
    assert mol_back.cart is True
    assert mol_back.basis == "sto-3g"
    np.testing.assert_allclose(
        mol_back.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"), atol=1e-12
    )

    # Open-shell radical + mf unwrapping
    pmol_oh = pyscf_gto.M(
        atom="O 0 0 0; H 0 0 0.97", basis="sto-3g", charge=0, spin=1, verbose=0
    )
    oh_mf_stub = types.SimpleNamespace(mol=pmol_oh)
    gdft_oh = interop.from_pyscf(oh_mf_stub)
    assert gdft_oh.spin == 1
    assert gdft_oh.nelec == (5, 4)


# ---------------------------------------------------------------------------
# 3. MolSSI QCSchema / QCElemental / QCEngineHarness
# ---------------------------------------------------------------------------


def test_qcel_and_qcengine_harness() -> None:
    import qcelemental as qcel

    mol = _h2o_mol("sto-3g")
    qmol = interop.to_qcel(mol)
    assert isinstance(qmol, qcel.models.Molecule)
    assert list(qmol.symbols) == ["O", "H", "H"]
    np.testing.assert_allclose(qmol.geometry, mol.atom_coords(unit="Bohr"), atol=1e-12)

    mol_from_obj = interop.from_qcel(qmol, basis="sto-3g")
    np.testing.assert_allclose(
        mol_from_obj.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"), atol=1e-12
    )

    qdict = interop.to_qcel(mol, as_dict=True)
    assert isinstance(qdict, dict)
    mol_from_dict = interop.from_qcel(qdict, basis="sto-3g")
    np.testing.assert_allclose(
        mol_from_dict.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"), atol=1e-12
    )

    harness = interop.QCEngineHarness()
    assert harness.found() is True

    # AtomicInput: energy, gradient, hessian
    for driver in ("energy", "gradient", "hessian"):
        res = harness.compute(
            {
                "schema_name": "qcschema_input",
                "schema_version": 1,
                "driver": driver,
                "model": {"method": "hf", "basis": "sto-3g"},
                "molecule": qdict,
            },
            config={"ncores": 2},
        )
        assert res["schema_name"] == "qcschema_output"
        assert res["success"] is True
        assert res["driver"] == driver
        # Must be strictly JSON-serializable
        assert json.loads(json.dumps(res))["success"] is True
        if driver == "energy":
            assert isinstance(res["return_result"], float)
        elif driver == "gradient":
            assert np.asarray(res["return_result"]).shape == (3, 3)
        else:
            assert np.asarray(res["return_result"]).size == (3 * mol.natm) ** 2

    # OptimizationInput -> OptimizationResult on stretched H2
    h2_stretched = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    opt_res = harness.compute(
        {
            "schema_name": "qcschema_optimization_input",
            "schema_version": 1,
            "initial_molecule": interop.to_qcel(h2_stretched, as_dict=True),
            "input_specification": {
                "schema_name": "qcschema_input",
                "schema_version": 1,
                "driver": "gradient",
                "model": {"method": "hf", "basis": "sto-3g"},
                "keywords": {"nthreads": 2},
            },
            "keywords": {"maxsteps": 20},
        }
    )
    assert opt_res["schema_name"] == "qcschema_optimization_output"
    assert opt_res["success"] is True
    assert len(opt_res["energies"]) == 1
    assert len(opt_res["trajectory"]) == 1
    final_mol = interop.from_qcel(opt_res["final_molecule"], basis="sto-3g")
    r_eq = float(
        np.linalg.norm(
            final_mol.atom_coords(unit="Angstrom")[1]
            - final_mol.atom_coords(unit="Angstrom")[0]
        )
    )
    assert 0.65 < r_eq < 0.80
    assert json.loads(json.dumps(opt_res))["success"] is True


# ---------------------------------------------------------------------------
# 4. RDKit (duck-typed protocol + optional import guard)
# ---------------------------------------------------------------------------


@dataclass
class _MockPos:
    x: float
    y: float
    z: float


@dataclass
class _MockRDAtom:
    z: int
    sym: str
    chg: int = 0
    rad: int = 0

    def GetAtomicNum(self) -> int:
        return self.z

    def GetSymbol(self) -> str:
        return self.sym

    def GetFormalCharge(self) -> int:
        return self.chg

    def GetNumRadicalElectrons(self) -> int:
        return self.rad


class _MockRDConformer:
    def __init__(self, coords: list[tuple[float, float, float]]) -> None:
        self._coords = coords

    def GetAtomPosition(self, idx: int) -> _MockPos:
        x, y, z = self._coords[idx]
        return _MockPos(x, y, z)


class _MockRDMol:
    def __init__(
        self, atoms: list[_MockRDAtom], coords: list[tuple[float, float, float]]
    ) -> None:
        self._atoms = atoms
        self._conf = _MockRDConformer(coords)

    def GetAtoms(self) -> list[_MockRDAtom]:
        return self._atoms

    def GetConformer(self, conf_id: int = 0) -> _MockRDConformer:
        assert conf_id == 0
        return self._conf


def test_rdkit_duck_typed_and_guard() -> None:
    # Neutral OH radical (charge=0, spin=1 from 1 radical electron)
    rdmol = _MockRDMol(
        atoms=[_MockRDAtom(8, "O", chg=0, rad=1), _MockRDAtom(1, "H", chg=0, rad=0)],
        coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.97)],
    )
    mol = interop.from_rdkit(rdmol, conf_id=0, basis="sto-3g")
    assert mol.natm == 2
    assert mol.charge == 0
    assert mol.spin == 1
    np.testing.assert_allclose(
        mol.atom_coords(unit="Angstrom")[1], [0.0, 0.0, 0.97], atol=1e-12
    )

    # Charged H3O+
    rd_h3o = _MockRDMol(
        atoms=[
            _MockRDAtom(8, "O", chg=1),
            _MockRDAtom(1, "H"),
            _MockRDAtom(1, "H"),
            _MockRDAtom(1, "H"),
        ],
        coords=[
            (0.0, 0.0, 0.0),
            (0.95, 0.0, 0.0),
            (-0.47, 0.82, 0.0),
            (-0.47, -0.82, 0.0),
        ],
    )
    mol_h3o = interop.from_rdkit(rd_h3o, basis="sto-3g")
    assert mol_h3o.charge == 1
    assert mol_h3o.spin == 0

    if "rdkit" not in sys.modules:
        with pytest.raises(ImportError, match="RDKit"):
            interop.to_rdkit(mol)


# ---------------------------------------------------------------------------
# 5. Pymatgen (duck-typed Molecule & periodic Structure + guard)
# ---------------------------------------------------------------------------


def test_pymatgen_duck_typed_and_guard() -> None:
    site_o = types.SimpleNamespace(
        specie=types.SimpleNamespace(symbol="O"), coords=np.array([0.0, 0.0, 0.1173])
    )
    site_h1 = types.SimpleNamespace(
        specie=types.SimpleNamespace(symbol="H"),
        coords=np.array([0.0, 0.7572, -0.4692]),
    )
    site_h2 = types.SimpleNamespace(
        specie=types.SimpleNamespace(symbol="H"),
        coords=np.array([0.0, -0.7572, -0.4692]),
    )
    pmg_mol = types.SimpleNamespace(
        sites=[site_o, site_h1, site_h2], charge=0, spin_multiplicity=1
    )

    mol = interop.from_pymatgen(pmg_mol, basis="sto-3g")
    assert mol.natm == 3
    assert mol.charge == 0
    assert mol.spin == 0
    np.testing.assert_allclose(
        mol.atom_coords(unit="Angstrom")[1], [0.0, 0.7572, -0.4692], atol=1e-12
    )

    # Periodic Structure with lattice matrix
    lat = types.SimpleNamespace(matrix=np.diag([8.0, 8.0, 8.0]))
    pmg_struct = types.SimpleNamespace(
        species=[types.SimpleNamespace(symbol="H"), types.SimpleNamespace(symbol="H")],
        cart_coords=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
        lattice=lat,
        charge=0,
        spin_multiplicity=1,
    )
    smol = interop.from_pymatgen(pmg_struct, basis="sto-3g")
    assert smol.lattice is not None
    np.testing.assert_allclose(
        smol.lattice, np.diag([8.0, 8.0, 8.0]) * BOHR_PER_ANG, atol=1e-12
    )

    if "pymatgen" not in sys.modules:
        with pytest.raises(ImportError, match="Pymatgen"):
            interop.to_pymatgen(mol)


# ---------------------------------------------------------------------------
# 6. MDTraj / MDAnalysis / OpenMM (duck-typed protocols)
# ---------------------------------------------------------------------------


def test_mdtraj_mdanalysis_openmm() -> None:
    # MDTraj: nm -> Angstrom conversion + frame selection + unitcell_vectors
    top = types.SimpleNamespace(
        atoms=[
            types.SimpleNamespace(element=types.SimpleNamespace(symbol="H")),
            types.SimpleNamespace(element=types.SimpleNamespace(symbol="H")),
        ]
    )
    traj = types.SimpleNamespace(
        topology=top,
        xyz=np.array(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.074]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.080]],
            ],
            dtype=np.float64,
        ),
        unitcell_vectors=np.array(
            [np.diag([1.0, 1.0, 1.0]), np.diag([1.2, 1.2, 1.2])], dtype=np.float64
        ),
    )
    m_mdt = interop.from_mdtraj(traj, frame=1, basis="sto-3g")
    np.testing.assert_allclose(
        m_mdt.atom_coords(unit="Angstrom")[1], [0.0, 0.0, 0.80], atol=1e-12
    )
    assert m_mdt.lattice is not None
    np.testing.assert_allclose(
        m_mdt.lattice, np.diag([12.0, 12.0, 12.0]) * BOHR_PER_ANG, atol=1e-12
    )

    # MDAnalysis: Angstrom positions + total_charge
    ag = types.SimpleNamespace(
        positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], dtype=np.float64),
        elements=["H", "H"],
        total_charge=lambda: 0.0,
    )
    m_mda = interop.from_mdanalysis(ag, basis="sto-3g")
    np.testing.assert_allclose(
        m_mda.atom_coords(unit="Angstrom")[1], [0.0, 0.0, 0.74], atol=1e-12
    )

    # OpenMM: Quantity in nanometers and Angstroms with Vec3 objects
    omm_top = types.SimpleNamespace(
        atoms=lambda: [
            types.SimpleNamespace(element=types.SimpleNamespace(symbol="O")),
            types.SimpleNamespace(element=types.SimpleNamespace(symbol="H")),
            types.SimpleNamespace(element=types.SimpleNamespace(symbol="H")),
        ]
    )
    vec3_nm = [
        _MockPos(0.0, 0.0, 0.01173),
        _MockPos(0.0, 0.07572, -0.04692),
        _MockPos(0.0, -0.07572, -0.04692),
    ]
    q_nm = types.SimpleNamespace(_value=vec3_nm, unit="nanometer")
    m_omm_nm = interop.from_openmm(omm_top, q_nm, basis="sto-3g")
    np.testing.assert_allclose(
        m_omm_nm.atom_coords(unit="Angstrom")[1], [0.0, 0.7572, -0.4692], atol=1e-12
    )

    q_ang = types.SimpleNamespace(
        _value=[[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
        unit="angstrom",
    )
    m_omm_ang = interop.from_openmm(omm_top, q_ang, basis="sto-3g")
    np.testing.assert_allclose(
        m_omm_ang.atom_coords(unit="Angstrom"),
        m_omm_nm.atom_coords(unit="Angstrom"),
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 7. cclib (ccData-compatible schema)
# ---------------------------------------------------------------------------


def test_cclib_scf_and_g16() -> None:
    mol = _h2o_mol("sto-3g")
    mf = scf.RHF(mol, nthreads=2).run()
    cc = interop.to_cclib(mf, as_dict=True)

    required_keys = {
        "natom",
        "atomnos",
        "atomcoords",
        "charge",
        "mult",
        "scfenergies",
        "moenergies",
        "mocoeffs",
        "homos",
        "moments",
        "vibfreqs",
        "nbasis",
    }
    assert required_keys.issubset(cc.keys())
    assert cc["natom"] == 3
    assert cc["atomnos"] == [8, 1, 1]
    assert cc["charge"] == 0
    assert cc["mult"] == 1
    assert cc["nbasis"] == mf.nao
    assert cc["homos"] == [4]  # 10 electrons -> 5 occupied -> 0-based HOMO = 4
    np.testing.assert_allclose(
        cc["scfenergies"][0], mf.e_tot * HARTREE_TO_EV, atol=1e-10
    )
    np.testing.assert_allclose(
        cc["moenergies"][0], mf.mo_energy * HARTREE_TO_EV, atol=1e-10
    )
    assert np.asarray(cc["mocoeffs"]).shape == (1, mf.nmo, mf.nao)
    np.testing.assert_allclose(cc["mocoeffs"][0], mf.mo_coeff.T, atol=1e-12)
    assert len(cc["moments"]) == 2
    assert json.loads(json.dumps(cc))["natom"] == 3

    # Unrestricted open-shell cclib
    mol_oh = gdft.M(atom="O 0 0 0; H 0 0 0.97", basis="sto-3g", charge=0, spin=1)
    umf = scf.UHF(mol_oh, nthreads=2).run()
    cc_u = interop.to_cclib(umf, as_dict=True)
    assert cc_u["mult"] == 2
    assert len(cc_u["moenergies"]) == 2
    assert len(cc_u["mocoeffs"]) == 2
    assert cc_u["homos"] == [4, 3]

    # G16Result cclib export
    job = g16.G16Job.from_mol(
        gdft.M(atom="H 0 0 0; H 0 0 0.712", basis="sto-3g"),
        method="HF",
        freq=True,
        nproc=2,
    )
    res = job.run()
    cc_g16 = interop.to_cclib(res, as_dict=True)
    assert cc_g16["natom"] == 2
    assert len(cc_g16["vibfreqs"]) >= 1
    assert json.loads(json.dumps(cc_g16))["natom"] == 2


# ---------------------------------------------------------------------------
# 8. SciPy (scipy.optimize.minimize with warm wavefunction reuse)
# ---------------------------------------------------------------------------


def test_scipy_minimize_bfgs_and_lbfgsb() -> None:
    from scipy.optimize import minimize

    mol = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    mf = scf.RHF(mol, nthreads=2).run()

    fn = interop.scipy_objective(mf, unit="Bohr")
    x0 = mol.atom_coords(unit="Bohr").reshape(-1)
    res = minimize(
        fn, x0, method="BFGS", jac=True, options={"gtol": 1e-4, "maxiter": 15}
    )
    assert res.success
    coords_eq = res.x.reshape(2, 3) * ANG_PER_BOHR
    r_eq = float(np.linalg.norm(coords_eq[1] - coords_eq[0]))
    assert 0.68 < r_eq < 0.76
    assert res.fun < mf.e_tot

    # Also verify Angstrom unit scaling with L-BFGS-B
    fn_ang = interop.scipy_objective(mf, unit="Angstrom")
    e_a, g_a = fn_ang(mol.atom_coords(unit="Angstrom").reshape(-1))
    e_b, g_b = fn(x0)
    np.testing.assert_allclose(e_a, e_b, atol=1e-10)
    np.testing.assert_allclose(g_a, g_b * BOHR_PER_ANG, atol=1e-9)


# ---------------------------------------------------------------------------
# 9. PyTorch & JAX Differentiable Bridges (guards + mocked end-to-end autograd)
# ---------------------------------------------------------------------------


def test_torch_and_jax_bridges(monkeypatch: pytest.MonkeyPatch) -> None:
    mol = gdft.M(atom=_H2_ATOM, basis="sto-3g")
    mf_ref = scf.RHF(mol, nthreads=2).run()
    grad_ref = mf_ref.nuc_grad_method().kernel()
    coords_bohr = mol.atom_coords(unit="Bohr")

    # Informative ImportError when torch/jax are not installed
    if "torch" not in sys.modules:
        with pytest.raises(ImportError, match="PyTorch"):
            interop.torch_energy_and_forces(mol, xc="hf")
    if "jax" not in sys.modules:
        with pytest.raises(ImportError, match="JAX"):
            interop.jax_energy_and_grad(mol, xc="hf")

    # Lightweight mock PyTorch exercising torch.autograd.Function forward & backward
    class _FakeTensor:
        def __init__(
            self, arr: Any, dtype: Any = np.float64, device: str = "cpu"
        ) -> None:
            self._arr = np.asarray(arr, dtype=dtype)
            self.dtype = dtype
            self.device = device
            self.shape = self._arr.shape

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def reshape(self, shape: tuple[int, ...]) -> _FakeTensor:
            return _FakeTensor(
                self._arr.reshape(shape), dtype=self.dtype, device=self.device
            )

        def __mul__(self, other: Any) -> _FakeTensor:
            rhs = other._arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self._arr * rhs, dtype=self.dtype, device=self.device)

        def __rmul__(self, other: Any) -> _FakeTensor:
            return self.__mul__(other)

    class _FakeCtx:
        def save_for_backward(self, *tensors: Any) -> None:
            self.saved_tensors = tensors

    class _FakeFunction:
        @classmethod
        def apply(cls, *args: Any) -> Any:
            ctx = _FakeCtx()
            out = cls.forward(ctx, *args)
            out._ctx = ctx
            out._fn = cls
            return out

    fake_torch = types.ModuleType("torch")
    fake_torch.autograd = types.SimpleNamespace(Function=_FakeFunction)  # type: ignore[attr-defined]
    fake_torch.as_tensor = lambda x, dtype=np.float64, device="cpu": _FakeTensor(
        x, dtype=dtype, device=device
    )  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    Fn = interop.torch_energy_and_forces(mol, xc="hf", nthreads=2)
    assert issubclass(Fn, _FakeFunction)
    c_t = _FakeTensor(coords_bohr)
    e_t = Fn.apply(c_t)
    np.testing.assert_allclose(e_t.numpy(), mf_ref.e_tot, atol=1e-10)
    g_t = Fn.backward(e_t._ctx, _FakeTensor(1.0))
    np.testing.assert_allclose(g_t.numpy(), grad_ref, atol=1e-9)

    # Lightweight mock JAX exercising custom_vjp + pure_callback forward & backward
    class _FakeCustomVJP:
        def __init__(self, fn: Any) -> None:
            self.fn = fn
            self.fwd = None
            self.bwd = None

        def defvjp(self, fwd: Any, bwd: Any) -> None:
            self.fwd = fwd
            self.bwd = bwd

        def __call__(self, x: Any) -> Any:
            return self.fn(x)

    fake_jax = types.ModuleType("jax")
    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.float64 = np.float64  # type: ignore[attr-defined]
    fake_jnp.asarray = np.asarray  # type: ignore[attr-defined]
    fake_jax.ShapeDtypeStruct = lambda shape, dtype: (shape, dtype)  # type: ignore[attr-defined]
    fake_jax.pure_callback = lambda cb, _spec, x: cb(x)  # type: ignore[attr-defined]
    fake_jax.custom_vjp = _FakeCustomVJP  # type: ignore[attr-defined]
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)

    jax_fn = interop.jax_energy_and_grad(mol, xc="hf", nthreads=2)
    e_val = jax_fn(coords_bohr)
    np.testing.assert_allclose(e_val, mf_ref.e_tot, atol=1e-10)
    e_fwd, res_vjp = jax_fn.fwd(coords_bohr)
    (g_bwd,) = jax_fn.bwd(res_vjp, 1.0)
    np.testing.assert_allclose(e_fwd, mf_ref.e_tot, atol=1e-10)
    np.testing.assert_allclose(g_bwd, grad_ref, atol=1e-9)


# ---------------------------------------------------------------------------
# 10. Tabular & Scientific Data Formats (Tables / Pandas / Polars / NPZ / HDF5 / XYZ / SDF / FCHK / Molden)
# ---------------------------------------------------------------------------


def test_tables_pandas_polars(monkeypatch: pytest.MonkeyPatch) -> None:
    mol = _h2o_mol("sto-3g")
    mf = scf.RHF(mol, nthreads=2).run()

    orb_rows = interop.to_table(mf, kind="orbitals")
    assert len(orb_rows) == mf.nmo
    assert orb_rows[0]["spin"] == "restricted"
    np.testing.assert_allclose(
        orb_rows[0]["energy_ev"], mf.mo_energy[0] * HARTREE_TO_EV, atol=1e-10
    )

    mul_rows = interop.to_table(mf, kind="mulliken")
    assert len(mul_rows) == 3
    assert sum(r["charge"] for r in mul_rows) == pytest.approx(0.0, abs=1e-10)

    # Harmonic analysis dict -> table
    hess = mf.Hessian().kernel()
    harm = hessian.thermo.harmonic_analysis(mol, hess)
    freq_rows = interop.to_table(harm)
    assert len(freq_rows) == len(harm["freq_wavenumber"])

    # PES scan dict -> table
    scan_rows = interop.to_table(
        {"coords": [0.7, 0.8, 0.9], "energies": [-1.10, -1.12, -1.09]}
    )
    assert len(scan_rows) == 3
    assert scan_rows[1]["rel_energy_kcal"] == pytest.approx(0.0, abs=1e-12)

    if "pandas" not in sys.modules:
        with pytest.raises(ImportError, match="Pandas"):
            interop.to_pandas(mf)
    if "polars" not in sys.modules:
        with pytest.raises(ImportError, match="Polars"):
            interop.to_polars(mf)

    # Mock pandas & polars DataFrame constructors
    fake_pd = types.ModuleType("pandas")
    fake_pd.DataFrame = lambda rows: {"backend": "pandas", "rows": rows}  # type: ignore[attr-defined]
    fake_pl = types.ModuleType("polars")
    fake_pl.DataFrame = lambda rows: {"backend": "polars", "rows": rows}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pandas", fake_pd)
    monkeypatch.setitem(sys.modules, "polars", fake_pl)

    assert interop.to_pandas(mf)["backend"] == "pandas"
    assert len(interop.to_pandas(mf)["rows"]) == mf.nmo
    assert interop.to_polars(mf, kind="mulliken")["backend"] == "polars"
    assert len(interop.to_polars(mf, kind="mulliken")["rows"]) == 3


def test_npz_hdf5_xyz_sdf_fchk_molden_in_memory() -> None:
    mol = _h2o_mol("sto-3g")
    mf = dft.RKS(mol, xc="pbe", nthreads=2).run()

    # Strictly in-memory NPZ roundtrip
    npz_buf = interop.to_npz_bytes(mf)
    assert isinstance(npz_buf, bytes) and len(npz_buf) > 0
    restored = interop.from_npz_bytes(npz_buf)
    assert restored["converged"] is True
    assert restored["e_tot"] == pytest.approx(mf.e_tot, abs=1e-12)
    assert restored["mol"].natm == 3
    np.testing.assert_allclose(restored["mo_energy"], mf.mo_energy, atol=1e-12)
    np.testing.assert_allclose(restored["mo_coeff"], mf.mo_coeff, atol=1e-12)
    np.testing.assert_allclose(restored["dm"], mf.make_rdm1(), atol=1e-12)

    # Strictly in-memory HDF5 roundtrip (real h5py)
    h5_buf = interop.to_hdf5_bytes(mf)
    assert isinstance(h5_buf, bytes) and len(h5_buf) > 0
    restored_h5 = interop.from_hdf5_bytes(h5_buf)
    assert restored_h5["e_tot"] == pytest.approx(mf.e_tot, abs=1e-12)
    np.testing.assert_allclose(restored_h5["mo_coeff"], mf.mo_coeff, atol=1e-12)

    # XYZ single- and multi-frame roundtrip
    xyz_txt = interop.to_xyz(mol, comment="frame0")
    mol_xyz = interop.from_xyz(xyz_txt, basis="sto-3g")
    np.testing.assert_allclose(
        mol_xyz.atom_coords(unit="Angstrom"),
        mol.atom_coords(unit="Angstrom"),
        atol=1e-6,
    )
    multi_xyz = xyz_txt + interop.to_xyz(
        gdft.M(atom=_H2_ATOM, basis="sto-3g"), comment="frame1"
    )
    mol_f1 = interop.from_xyz(multi_xyz, basis="sto-3g", frame=1)
    assert mol_f1.natm == 2

    # SDF via compiled C11 gdft.pgauss.parse_sdf
    sdf_txt = (
        "water\n"
        "  gdft\n"
        "\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.1173 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.0000    0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    0.0000   -0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0  0  0  0\n"
        "  1  3  1  0  0  0  0\n"
        "M  END\n"
        "$$$$\n"
    )
    mol_sdf = interop.from_sdf(sdf_txt, basis="sto-3g")
    assert mol_sdf.natm == 3
    np.testing.assert_allclose(
        mol_sdf.atom_coords(unit="Angstrom"),
        mol.atom_coords(unit="Angstrom"),
        atol=1e-4,
    )

    # FCHK via compiled C11 gdft.pgauss.parse_fchk
    fchk_txt = interop.to_fchk(mf)
    mol_fchk = interop.from_fchk(fchk_txt)
    assert mol_fchk.natm == 3
    assert mol_fchk.basis.lower() == "sto-3g"
    np.testing.assert_allclose(
        mol_fchk.atom_coords(unit="Bohr"), mol.atom_coords(unit="Bohr"), atol=1e-6
    )

    # Molden in-memory formatting
    molden_txt = interop.to_molden(mf)
    assert "[Molden Format]" in molden_txt
    assert "[MO]" in molden_txt

    # Validation errors on bad inputs
    with pytest.raises(GDFTValidationError):
        interop.from_xyz("", basis="sto-3g")
    with pytest.raises(GDFTValidationError):
        interop.to_table("unsupported")
