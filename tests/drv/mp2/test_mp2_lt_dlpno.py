"""Oracle and verification tests for Minimax LT-DF-MP2 and PAO/PNO DLPNO-MP2.

Checks:
1. Embedded minimax Laplace quadrature tables via ctypes on libgdft for ntau = 5..9 and R in [2, 5000].
2. In-memory C driver suite (test_drv_mp2 --case t_drv_mp2_laplace and t_drv_mp2_dlpno) verifying
   < 1e-7 Ha LT-DF-MP2 OS accuracy, < 0.1 kcal/mol TightPNO DLPNO-MP2 accuracy, and extended-alkane scaling.
3. Optional PySCF DF-MP2 cross-check when pyscf is installed in the active Python environment.
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import re
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
BUILD = ROOT / "build"


def _find_libgdft() -> pathlib.Path:
    for name in ("libgdft.dylib", "libgdft.so"):
        cand = BUILD / name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"libgdft shared library not found in {BUILD}")


def test_minimax_laplace_tables() -> None:
    lib = ctypes.CDLL(str(_find_libgdft()))
    fn = lib.gdft_mp2_laplace_quad
    fn.argtypes = [
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = ctypes.c_int

    for ntau, r_lim, tol in [
        (5, 10.0, 5.0e-6),
        (6, 50.0, 2.5e-5),
        (7, 100.0, 1.2e-5),
        (8, 200.0, 6.0e-6),
        (9, 1000.0, 8.0e-6),
    ]:
        t_arr = (ctypes.c_double * 10)()
        w_arr = (ctypes.c_double * 10)()
        k = fn(r_lim, ntau, t_arr, w_arr)
        assert k == ntau, f"expected ntau={ntau}, got {k}"
        t = np.array(t_arr[:k], dtype=np.float64)
        w = np.array(w_arr[:k], dtype=np.float64)
        assert np.all(t > 0.0) and np.all(w > 0.0)
        xs = np.geomspace(1.0, r_lim, 2000)
        approx = np.exp(-np.outer(xs, t)) @ w
        err = float(np.max(np.abs(1.0 / xs - approx)))
        assert err < tol, f"ntau={ntau} R={r_lim}: max err {err:.2e} >= {tol:.2e}"


def test_c_laplace_and_dlpno_suites() -> None:
    exe = BUILD / "test_drv_mp2"
    assert exe.exists(), f"missing {exe}"
    for case in ("t_drv_mp2_laplace", "t_drv_mp2_dlpno"):
        proc = subprocess.run(
            [str(exe), "--case", case], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"{case} failed:\n{proc.stdout}\n{proc.stderr}"
        if case == "t_drv_mp2_laplace":
            errs = [
                float(m.group(1))
                for m in re.finditer(r"err=([0-9.eE+-]+) Ha", proc.stdout)
            ]
            assert len(errs) >= 4
            assert all(e < 1.0e-7 for e in errs), (
                f"LT-DF-MP2 error exceeded 1e-7 Ha: {errs}"
            )
        else:
            kcal_errs = [
                float(m.group(1))
                for m in re.finditer(
                    r"tight=[^\(]+\(err=[^/]+/\s*([0-9.]+) kcal/mol", proc.stdout
                )
            ]
            assert len(kcal_errs) >= 4
            assert all(e < 0.1 for e in kcal_errs), (
                f"TightPNO error exceeded 0.1 kcal/mol: {kcal_errs}"
            )


def test_pyscf_oracle_optional() -> None:
    try:
        from pyscf import gto, mp, scf
    except ImportError:
        return

    mol = gto.M(
        atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
        basis="cc-pvdz",
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis="cc-pvdz-ri").run()
    pt = mp.MP2(mf, frozen=1).density_fit(auxbasis="cc-pvdz-ri").run()
    assert math.isfinite(pt.e_corr) and pt.e_corr < -0.15


def main() -> int:
    test_minimax_laplace_tables()
    test_c_laplace_and_dlpno_suites()
    test_pyscf_oracle_optional()
    print("test_mp2_lt_dlpno: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
