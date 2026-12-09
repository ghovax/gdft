"""In-memory adversarial concurrency, fork-safety, thread-resolution, and env-purity tests."""

from __future__ import annotations

import inspect
import os
from concurrent.futures import ThreadPoolExecutor

import gdft
import numpy as np
import pytest
from gdft import _ffi as ffi
from gdft import ad, cc, dft, gto, mcscf, ml, mp, scf, tdscf
from gdft._bridge import require_lib_gdft
from gdft.pbc import anharm
from gdft.scf import _resolve_nthreads

_FORBIDDEN_ENV = (
    "GDFT_COSX",
    "GDFT_CAS_SOLVER",
    "GDFT_TDDFT_RIS",
    "GDFT_DLPNO_CC",
    "GDFT_DLPNO_PRESET",
    "GDFT_DLPNO_STEOM",
    "GDFT_NO_PIN",
)

_H2O_ATOM = "O 0.0 0.0 0.0; H 0.0 -0.757 0.587; H 0.0 0.757 0.587"
_H2_ATOM = "H 0.0 0.0 0.0; H 0.0 0.0 0.74"


def _h2o(basis: str = "def2-svp") -> gto.Mole:
    """Build an in-memory water molecule."""
    return gto.M(atom=_H2O_ATOM, basis=basis, unit="Angstrom")


def _h2(basis: str = "sto-3g") -> gto.Mole:
    """Build an in-memory H2 molecule."""
    return gto.M(atom=_H2_ATOM, basis=basis, unit="Angstrom")


def test_thread_resolver_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unified full-core thread resolution and zero stray nthreads=1 defaults."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    expected = max(int(os.cpu_count() or 1), 1)
    assert _resolve_nthreads(0) == expected
    assert _resolve_nthreads(3) == 3

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert _resolve_nthreads(0) == 2
    assert _resolve_nthreads(4) == 4

    assert inspect.signature(scf._SCFBase.vjp).parameters["nthreads"].default == 0
    assert (
        inspect.signature(scf._SCFBase.cphf_response).parameters["nthreads"].default
        == 0
    )
    assert inspect.signature(ad.cphf_response).parameters["nthreads"].default == 0
    assert inspect.signature(ad.scf_vjp).parameters["nthreads"].default == 0
    assert inspect.signature(ad.mp2_vjp).parameters["nthreads"].default == 0
    assert inspect.signature(ad.tddft_vjp).parameters["nthreads"].default == 0
    assert inspect.signature(ad.opt_vjp).parameters["nthreads"].default == 0
    assert inspect.signature(ad.ddcosmo_vjp).parameters["nthreads"].default == 0
    assert inspect.signature(ml.eval_ex_hf).parameters["nthreads"].default == 0
    assert inspect.signature(ml.mlxc_eval).parameters["nthreads"].default == 0
    assert (
        inspect.signature(ml.LocalHybridMLXC.__init__).parameters["nthreads"].default
        == 0
    )
    assert anharm.AnharmConfig().nthreads == 0


def test_explicit_job_fields_and_zero_env_side_channels() -> None:
    """Verify explicit C gdft_job fields carry solver options with zero os.environ mutation."""
    env_before = dict(os.environ)

    mol = _h2("sto-3g")
    mf_cosx = scf.RHF(mol, nthreads=2).density_fit().COSX(True)
    job = ffi.gdft_job()
    require_lib_gdft().gdft_job_init(job)
    mf_cosx.apply_job_config(job)
    assert job.cosx == 1

    mf_nocosx = scf.RHF(mol, nthreads=2).COSX(False)
    mf_nocosx.apply_job_config(job)
    assert job.cosx == -1

    cc_obj = cc.CCSD(mf_cosx).DLPNO(True, preset="tight", steom=True)
    cc_obj.apply_job_config(job)
    assert job.cc_dlpno == 1
    assert job.cc_pno_preset == 2
    assert job.cc_steom == 1

    cas_dmrg = mcscf.CASSCF(mf_cosx, 2, 2).DMRG()
    cas_dmrg.apply_job_config(job)
    assert job.cas_solver == 1

    cas_shci = mcscf.CASSCF(mf_cosx, 2, 2).SHCI()
    cas_shci.apply_job_config(job)
    assert job.cas_solver == 2

    td_ris = tdscf.TDDFT(dft.RKS(mol, xc="pbe", nthreads=2)).RIS(True)
    td_ris.apply_job_config(job)
    assert job.td_ris == 1

    assert dict(os.environ) == env_before
    for key in _FORBIDDEN_ENV:
        assert key not in os.environ


def _run_rks() -> float:
    """Run in-memory PBE RKS on H2O."""
    mf = dft.RKS(_h2o("def2-svp"), xc="pbe", nthreads=2).run()
    assert mf.converged
    return float(mf.e_tot)


def _run_rijcosx() -> float:
    """Run in-memory B3LYP RIJCOSX on H2O."""
    mf = (
        dft.RKS(_h2o("def2-svp"), xc="b3lyp", nthreads=2).density_fit().COSX(True).run()
    )
    assert mf.converged
    return float(mf.e_tot)


def _run_mp2() -> float:
    """Run in-memory DF-MP2 on H2O."""
    mf = scf.RHF(_h2o("def2-svp"), nthreads=2).density_fit().run()
    assert mf.converged
    m = mp.MP2(mf).run()
    return float(m.e_tot)


def _run_tddft() -> float:
    """Run in-memory PBE TDDFT on H2O and return first singlet excitation energy."""
    mf = dft.RKS(_h2o("def2-svp"), xc="pbe", nthreads=2).run()
    assert mf.converged
    td = tdscf.TDDFT(mf, nstates=2).run()
    assert td.converged
    return float(td.e[0])


def _run_casscf() -> float:
    """Run in-memory CASSCF(2,2) on H2."""
    mf = scf.RHF(_h2("sto-3g"), nthreads=2).density_fit().run()
    assert mf.converged
    mc = mcscf.CASSCF(mf, 2, 2).run()
    assert mc.converged
    return float(mc.e_tot)


def test_concurrent_threadpool_all_methods() -> None:
    """Run RKS, RIJCOSX, MP2, TDDFT, and CASSCF concurrently and match serial to < 1e-10 Ha."""
    env_before = dict(os.environ)
    tasks = {
        "rks": _run_rks,
        "rijcosx": _run_rijcosx,
        "mp2": _run_mp2,
        "tddft": _run_tddft,
        "casscf": _run_casscf,
    }
    serial = {name: fn() for name, fn in tasks.items()}

    work_items = [(name, fn) for _ in range(2) for name, fn in tasks.items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [(name, pool.submit(fn)) for name, fn in work_items]
        results = [(name, fut.result()) for name, fut in futs]

    for name, val in results:
        diff = abs(val - serial[name])
        assert diff < 1e-10, (
            f"{name} concurrent mismatch: {val} vs {serial[name]} (diff={diff:.3e})"
        )

    assert dict(os.environ) == env_before
    for key in _FORBIDDEN_ENV:
        assert key not in os.environ


def test_runtime_after_fork_and_custom_xc_callback() -> None:
    """Verify fork-reset hook and serialized Python CFUNCTYPE custom XC callback."""
    lib = require_lib_gdft()
    lib.gdft_runtime_after_fork()

    mol = _h2("sto-3g")

    def _lda_x(
        _xc: str, rho: np.ndarray, spin: int = 0, **_kw: object
    ) -> tuple[np.ndarray, np.ndarray, None, None]:
        del spin
        r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-30)
        cx = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)
        exc = cx * r ** (1.0 / 3.0)
        vrho = (4.0 / 3.0) * exc
        return exc, vrho, None, None

    mf = dft.RKS(mol).define_xc_(_lda_x, xctype="LDA").run()
    assert mf.converged
    assert np.isfinite(mf.e_tot)
    assert gdft is not None
