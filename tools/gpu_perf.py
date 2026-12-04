"""Comprehensive GPU performance, roofline, bandwidth, and parity benchmark suite for libgdft."""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib as P
import sys
import time

import numpy as np

ROOT = P.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ffi" / "python"))

from gdft import _ffi


def _load_lib():
    if _ffi.LIB_GDFT is not None:
        return _ffi.LIB_GDFT
    raise RuntimeError("libgdft shared library not found in build/")


def _alloc_upload(lib, dev, arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    buf = ctypes.POINTER(_ffi.gdft_gpu_buf)()
    rc = lib.gdft_gpu_alloc(dev, arr.nbytes, ctypes.byref(buf))
    assert rc == 0, f"alloc failed: {rc}"
    rc = lib.gdft_gpu_upload(dev, buf, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes)
    assert rc == 0, f"upload failed: {rc}"
    return buf


def _time_gpu(lib, dev, fn, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    lib.gdft_gpu_sync(dev)
    lib.gdft_gpu_reset_stats(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    lib.gdft_gpu_sync(dev)
    dt = (time.perf_counter() - t0) / reps
    st = _ffi.gdft_gpu_stats()
    lib.gdft_gpu_get_stats(dev, ctypes.byref(st))
    gpu_s = (st.gpu_time_ns * 1e-9) / reps if st.gpu_time_ns > 0 else dt
    return dt, gpu_s


def _time_cpu(fn, warmup=1, reps=3):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def bench_bandwidth(lib, dev):
    results = []
    for mb in (1, 16, 64):
        nbytes = mb * 1024 * 1024
        host = np.ones(nbytes // 4, dtype=np.float32)
        b0 = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        b1 = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        lib.gdft_gpu_alloc(dev, nbytes, ctypes.byref(b0))
        lib.gdft_gpu_alloc(dev, nbytes, ctypes.byref(b1))
        lib.gdft_gpu_upload(dev, b0, host.ctypes.data_as(ctypes.c_void_p), nbytes)
        lib.gdft_gpu_sync(dev)
        dt_d2d, gpu_d2d = _time_gpu(
            lib,
            dev,
            lambda b1=b1, b0=b0, nb=nbytes: lib.gdft_gpu_copy(dev, b1, b0, nb),
            warmup=2,
            reps=10,
        )
        bw_d2d = (2.0 * nbytes) / (gpu_d2d * 1e9)
        results.append(
            {
                "mb": mb,
                "wall_ms": dt_d2d * 1e3,
                "gpu_ms": gpu_d2d * 1e3,
                "d2d_gbs": bw_d2d,
            }
        )
        lib.gdft_gpu_free(dev, b0)
        lib.gdft_gpu_free(dev, b1)
    return results


def bench_sgemm_roofline(lib, dev, sizes=(256, 512, 1024, 2048)):
    rng = np.random.default_rng(42)
    results = []
    for n in sizes:
        a = rng.standard_normal((n, n), dtype=np.float32)
        b = rng.standard_normal((n, n), dtype=np.float32)
        ga = _alloc_upload(lib, dev, a)
        gb = _alloc_upload(lib, dev, b)
        gc = ctypes.POINTER(_ffi.gdft_gpu_buf)()
        lib.gdft_gpu_alloc(dev, a.nbytes, ctypes.byref(gc))
        flops = 2.0 * n * n * n
        wall_g, gpu_s = _time_gpu(
            lib,
            dev,
            lambda n=n, ga=ga, gb=gb, gc=gc: lib.gdft_gpu_sgemm(
                dev, 0, 0, n, n, n, 1.0, ga, n, gb, n, 0.0, gc, n
            ),
            warmup=2,
            reps=5,
        )
        cpu_s = _time_cpu(lambda a=a, b=b: a @ b, warmup=1, reps=3)
        results.append(
            {
                "n": n,
                "gpu_wall_ms": wall_g * 1e3,
                "gpu_hw_ms": gpu_s * 1e3,
                "gpu_gflops": flops / (wall_g * 1e9),
                "cpu_ms": cpu_s * 1e3,
                "cpu_gflops": flops / (cpu_s * 1e9),
                "speedup": cpu_s / wall_g,
            }
        )
        lib.gdft_gpu_free(dev, ga)
        lib.gdft_gpu_free(dev, gb)
        lib.gdft_gpu_free(dev, gc)
    return results


def bench_qc_kernels(lib, dev, label, n, naux, nocc, np_pts):
    rng = np.random.default_rng(7)
    nvirt = n - nocc
    b_full = rng.standard_normal((naux, n, n), dtype=np.float32) * 0.1
    c_occ = rng.standard_normal((n, nocc), dtype=np.float32) * 0.2
    dens = (2.0 * (c_occ @ c_occ.T)).astype(np.float32)

    gb = _alloc_upload(lib, dev, b_full)
    gd = _alloc_upload(lib, dev, dens)
    gc = _alloc_upload(lib, dev, c_occ)
    gj = ctypes.POINTER(_ffi.gdft_gpu_buf)()
    gk = ctypes.POINTER(_ffi.gdft_gpu_buf)()
    gscr_j = ctypes.POINTER(_ffi.gdft_gpu_buf)()
    gscr_k = ctypes.POINTER(_ffi.gdft_gpu_buf)()
    lib.gdft_gpu_alloc(dev, n * n * 4, ctypes.byref(gj))
    lib.gdft_gpu_alloc(dev, n * n * 4, ctypes.byref(gk))
    lib.gdft_gpu_alloc(dev, naux * 4, ctypes.byref(gscr_j))
    lib.gdft_gpu_alloc(dev, naux * n * nocc * 4, ctypes.byref(gscr_k))

    # DF-J
    fl_j = 4.0 * naux * n * n
    wg_j, hw_j = _time_gpu(
        lib,
        dev,
        lambda: lib.gdft_gpu_df_j_f(dev, naux, n, gb, gd, gj, gscr_j),
        warmup=2,
        reps=5,
    )
    b2d = b_full.reshape(naux, n * n)
    d1d = dens.reshape(n * n)
    wc_j = _time_cpu(lambda: (b2d @ d1d) @ b2d, warmup=1, reps=3)

    # DF-K
    fl_k = 4.0 * naux * n * n * nocc
    wg_k, hw_k = _time_gpu(
        lib,
        dev,
        lambda: lib.gdft_gpu_df_k_f(dev, naux, n, nocc, gb, gc, gk, gscr_k),
        warmup=1,
        reps=3,
    )

    def _cpu_df_k():
        w = (b_full.reshape(naux * n, n) @ c_occ).reshape(naux, n, nocc)
        wt = np.transpose(w, (1, 0, 2)).reshape(n, naux * nocc)
        return wt @ wt.T

    wc_k = _time_cpu(_cpu_df_k, warmup=1, reps=2)

    # DF-MP2
    b_ov = rng.standard_normal((nocc, naux, nvirt), dtype=np.float32) * 0.05
    eo = np.linspace(-1.5, -0.3, nocc, dtype=np.float32)
    ev = np.linspace(0.2, 2.5, nvirt, dtype=np.float32)
    gbov = _alloc_upload(lib, dev, b_ov)
    geo = _alloc_upload(lib, dev, eo)
    gev = _alloc_upload(lib, dev, ev)
    eos, ess = ctypes.c_double(), ctypes.c_double()
    npairs = nocc * (nocc + 1) // 2
    fl_mp2 = npairs * (2.0 * nvirt * nvirt * naux + 8.0 * nvirt * nvirt)
    wg_mp2, hw_mp2 = _time_gpu(
        lib,
        dev,
        lambda: lib.gdft_gpu_mp2_e2_f(
            dev,
            naux,
            nocc,
            nvirt,
            gbov,
            geo,
            gev,
            None,
            ctypes.byref(eos),
            ctypes.byref(ess),
        ),
        warmup=1,
        reps=2,
    )

    def _cpu_mp2():
        ec = 0.0
        for i in range(nocc):
            bi = b_ov[i]
            for j in range(i, nocc):
                kab = bi.T @ b_ov[j]
                denom = (eo[i] + eo[j]) - ev[:, None] - ev[None, :]
                wt = 1.0 if i == j else 2.0
                ec += wt * float(np.sum(kab * (2.0 * kab - kab.T) / denom))
        return ec

    wc_mp2 = _time_cpu(_cpu_mp2, warmup=1, reps=1)

    # XC GGA rho + Vxc
    phi = rng.standard_normal((n, np_pts), dtype=np.float32) * 0.2
    dx = rng.standard_normal((n, np_pts), dtype=np.float32) * 0.2
    dy = rng.standard_normal((n, np_pts), dtype=np.float32) * 0.2
    dz = rng.standard_normal((n, np_pts), dtype=np.float32) * 0.2
    wr = rng.standard_normal(np_pts, dtype=np.float32) * 0.1
    wx = rng.standard_normal(np_pts, dtype=np.float32) * 0.1
    wy = rng.standard_normal(np_pts, dtype=np.float32) * 0.1
    wz = rng.standard_normal(np_pts, dtype=np.float32) * 0.1
    gphi = _alloc_upload(lib, dev, phi)
    gdx = _alloc_upload(lib, dev, dx)
    gdy = _alloc_upload(lib, dev, dy)
    gdz = _alloc_upload(lib, dev, dz)
    gwr = _alloc_upload(lib, dev, wr)
    gwx = _alloc_upload(lib, dev, wx)
    gwy = _alloc_upload(lib, dev, wy)
    gwz = _alloc_upload(lib, dev, wz)
    grho, ggrad, gvxc, gscr_xc = (
        ctypes.POINTER(_ffi.gdft_gpu_buf)(),
        ctypes.POINTER(_ffi.gdft_gpu_buf)(),
        ctypes.POINTER(_ffi.gdft_gpu_buf)(),
        ctypes.POINTER(_ffi.gdft_gpu_buf)(),
    )
    lib.gdft_gpu_alloc(dev, np_pts * 4, ctypes.byref(grho))
    lib.gdft_gpu_alloc(dev, 3 * np_pts * 4, ctypes.byref(ggrad))
    lib.gdft_gpu_alloc(dev, n * n * 4, ctypes.byref(gvxc))
    lib.gdft_gpu_alloc(dev, n * np_pts * 4, ctypes.byref(gscr_xc))
    fl_xc = 2.0 * n * n * np_pts + 8.0 * n * np_pts
    wg_rho, hw_rho = _time_gpu(
        lib,
        dev,
        lambda: lib.gdft_gpu_xc_rho_f(
            dev, n, np_pts, 1, gphi, gdx, gdy, gdz, gd, grho, ggrad, gscr_xc
        ),
        2,
        5,
    )
    wc_rho = _time_cpu(lambda: np.sum(phi * (dens @ phi), axis=0), 1, 3)
    wg_vxc, hw_vxc = _time_gpu(
        lib,
        dev,
        lambda: lib.gdft_gpu_xc_vxc_f(
            dev, n, np_pts, 1, gphi, gdx, gdy, gdz, gwr, gwx, gwy, gwz, gvxc, gscr_xc
        ),
        2,
        5,
    )
    wc_vxc = _time_cpu(
        lambda: phi @ (0.5 * wr * phi + wx * dx + wy * dy + wz * dz).T, 1, 3
    )

    for b in (
        gb,
        gd,
        gc,
        gj,
        gk,
        gscr_j,
        gscr_k,
        gbov,
        geo,
        gev,
        gphi,
        gdx,
        gdy,
        gdz,
        gwr,
        gwx,
        gwy,
        gwz,
        grho,
        ggrad,
        gvxc,
        gscr_xc,
    ):
        lib.gdft_gpu_free(dev, b)

    return {
        "case": label,
        "dims": {"n": n, "naux": naux, "nocc": nocc, "nvirt": nvirt, "np": np_pts},
        "df_j": {
            "gpu_ms": wg_j * 1e3,
            "gpu_hw_ms": hw_j * 1e3,
            "gpu_gflops": fl_j / (wg_j * 1e9),
            "cpu_ms": wc_j * 1e3,
            "speedup": wc_j / wg_j,
        },
        "df_k": {
            "gpu_ms": wg_k * 1e3,
            "gpu_hw_ms": hw_k * 1e3,
            "gpu_gflops": fl_k / (wg_k * 1e9),
            "cpu_ms": wc_k * 1e3,
            "speedup": wc_k / wg_k,
        },
        "mp2_e2": {
            "gpu_ms": wg_mp2 * 1e3,
            "gpu_hw_ms": hw_mp2 * 1e3,
            "gpu_gflops": fl_mp2 / (wg_mp2 * 1e9),
            "cpu_ms": wc_mp2 * 1e3,
            "speedup": wc_mp2 / wg_mp2,
        },
        "xc_rho": {
            "gpu_ms": wg_rho * 1e3,
            "gpu_hw_ms": hw_rho * 1e3,
            "gpu_gflops": fl_xc / (wg_rho * 1e9),
            "cpu_ms": wc_rho * 1e3,
            "speedup": wc_rho / wg_rho,
        },
        "xc_vxc": {
            "gpu_ms": wg_vxc * 1e3,
            "gpu_hw_ms": hw_vxc * 1e3,
            "gpu_gflops": fl_xc / (wg_vxc * 1e9),
            "cpu_ms": wc_vxc * 1e3,
            "speedup": wc_vxc / wg_vxc,
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description="libgdft GPU performance and roofline benchmark suite"
    )
    ap.add_argument(
        "--json", type=str, default="", help="Optional path to emit JSON report"
    )
    args = ap.parse_args()
    lib = _load_lib()
    dev = ctypes.POINTER(_ffi.gdft_gpu_dev)()
    assert lib.gdft_gpu_init(0, 0, ctypes.byref(dev)) == 0
    info = _ffi.gdft_gpu_info()
    lib.gdft_gpu_get_info(dev, ctypes.byref(info))
    print(
        f"GPU Device: {info.name.decode()} | backend={info.backend} | unified={info.unified_memory} "
        f"| working_set={info.vram_bytes / (1024**3):.2f} GiB | max_buf={info.max_buffer_bytes / (1024**3):.2f} GiB "
        f"| mps={info.mps_supported} | simdgroup={info.simdgroup_matrix}"
    )
    bw = bench_bandwidth(lib, dev)
    print("\n--- Memory Bandwidth (D2D Blit) ---")
    for r in bw:
        print(
            f"  {r['mb']:3d} MiB: wall={r['wall_ms']:.3f} ms | gpu={r['gpu_ms']:.3f} ms | bw={r['d2d_gbs']:.1f} GB/s"
        )

    sg = bench_sgemm_roofline(lib, dev)
    print("\n--- SGEMM Roofline (Metal MPS vs CPU BLAS) ---")
    for r in sg:
        print(
            f"  N={r['n']:4d}: GPU={r['gpu_wall_ms']:7.3f} ms ({r['gpu_gflops']:7.1f} GFLOP/s) "
            f"| CPU={r['cpu_ms']:7.3f} ms ({r['cpu_gflops']:7.1f} GFLOP/s) | speedup={r['speedup']:.2f}x"
        )

    cases = [
        ("anthracene/cc-pVDZ", 260, 900, 47, 16384),
        ("anthracene/cc-pVTZ-scale", 560, 1800, 47, 16384),
    ]
    qc = []
    print("\n--- Quantum-Chemistry Kernels (Metal GPU vs CPU) ---")
    for label, n, naux, nocc, np_pts in cases:
        res = bench_qc_kernels(lib, dev, label, n, naux, nocc, np_pts)
        qc.append(res)
        print(
            f"  [{label}] n={n}, naux={naux}, nocc={nocc}, nvirt={n - nocc}, np={np_pts}"
        )
        for k in ("df_j", "df_k", "mp2_e2", "xc_rho", "xc_vxc"):
            m = res[k]
            print(
                f"    {k:7s}: GPU={m['gpu_ms']:7.2f} ms ({m['gpu_gflops']:7.1f} GFLOP/s) "
                f"| CPU={m['cpu_ms']:7.2f} ms | speedup={m['speedup']:.2f}x"
            )

    lib.gdft_gpu_shutdown(dev)
    if args.json:
        P.Path(args.json).write_text(
            json.dumps({"bandwidth": bw, "sgemm": sg, "qc": qc}, indent=2)
        )


if __name__ == "__main__":
    main()
