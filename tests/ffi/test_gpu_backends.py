"""In-memory GPU backend discovery, vtable parity, Metal Ozaki FP64, and leak tests."""

from __future__ import annotations

import ctypes
import pathlib
import re

import numpy as np
import pytest
from gdft import _ffi

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_lib() -> ctypes.CDLL:
    for cand in (
        _REPO_ROOT / "build" / "libgdft.dylib",
        _REPO_ROOT / "build" / "libgdft.so",
    ):
        if cand.is_file():
            lib = ctypes.CDLL(str(cand))
            break
    else:
        assert _ffi.LIB_GDFT is not None, "libgdft shared library not found"
        lib = _ffi.LIB_GDFT

    lib.gdft_gpu_available.argtypes = [ctypes.c_int]
    lib.gdft_gpu_available.restype = ctypes.c_int
    lib.gdft_gpu_init.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gdft_gpu_init.restype = ctypes.c_int
    lib.gdft_gpu_shutdown.argtypes = [ctypes.c_void_p]
    lib.gdft_gpu_shutdown.restype = None
    lib.gdft_gpu_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ffi.gdft_gpu_info),
    ]
    lib.gdft_gpu_get_info.restype = ctypes.c_int
    lib.gdft_gpu_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ffi.gdft_gpu_stats),
    ]
    lib.gdft_gpu_get_stats.restype = ctypes.c_int
    lib.gdft_gpu_reset_stats.argtypes = [ctypes.c_void_p]
    lib.gdft_gpu_reset_stats.restype = None
    lib.gdft_gpu_get_ops.argtypes = [ctypes.c_void_p]
    lib.gdft_gpu_get_ops.restype = ctypes.POINTER(_ffi.gdft_gpu_ops)
    lib.gdft_gpu_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gdft_gpu_alloc.restype = ctypes.c_int
    lib.gdft_gpu_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.gdft_gpu_free.restype = None
    lib.gdft_gpu_upload.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.gdft_gpu_upload.restype = ctypes.c_int
    lib.gdft_gpu_download.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.gdft_gpu_download.restype = ctypes.c_int
    lib.gdft_gpu_dgemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.gdft_gpu_dgemm.restype = ctypes.c_int
    lib.gdft_gpu_dsyrk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.gdft_gpu_dsyrk.restype = ctypes.c_int
    lib.gdft_gpu_dgemm_strided_batched.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.gdft_gpu_dgemm_strided_batched.restype = ctypes.c_int
    lib.gdft_gpu_ozaki_dgemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gdft_gpu_ozaki_dgemm.restype = ctypes.c_int
    lib.gdft_gpu_dsyrk_ozaki.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gdft_gpu_dsyrk_ozaki.restype = ctypes.c_int
    return lib


@pytest.fixture(scope="module")
def gpu_lib() -> ctypes.CDLL:
    return _load_lib()


def test_backend_discovery_info(gpu_lib: ctypes.CDLL) -> None:
    assert gpu_lib.gdft_gpu_available(_ffi.GDFT_GPU_BACKEND_NONE) == 1
    assert gpu_lib.gdft_gpu_available(_ffi.GDFT_GPU_BACKEND_AUTO) in (0, 1)
    for b in (
        _ffi.GDFT_GPU_BACKEND_METAL,
        _ffi.GDFT_GPU_BACKEND_CUDA,
        _ffi.GDFT_GPU_BACKEND_HIP,
    ):
        assert gpu_lib.gdft_gpu_available(b) in (0, 1)

    dev = ctypes.c_void_p()
    assert (
        gpu_lib.gdft_gpu_init(_ffi.GDFT_GPU_BACKEND_AUTO, 0, ctypes.byref(dev))
        == _ffi.GDFT_GPU_OK
    )
    try:
        info = _ffi.gdft_gpu_info()
        assert gpu_lib.gdft_gpu_get_info(dev, ctypes.byref(info)) == _ffi.GDFT_GPU_OK
        assert info.backend in (
            _ffi.GDFT_GPU_BACKEND_NONE,
            _ffi.GDFT_GPU_BACKEND_METAL,
            _ffi.GDFT_GPU_BACKEND_CUDA,
            _ffi.GDFT_GPU_BACKEND_HIP,
        )
        assert len(info.name.decode()) > 0
        ops_ptr = gpu_lib.gdft_gpu_get_ops(dev)
        assert bool(ops_ptr)
        ops = ops_ptr.contents
        assert ops.backend_id == info.backend
        for field_name, _ in _ffi.gdft_gpu_ops._fields_:
            if field_name == "backend_id":
                continue
            if info.backend == _ffi.GDFT_GPU_BACKEND_NONE and field_name.startswith(
                ("graph_", "ozaki_")
            ):
                continue
            if info.backend == _ffi.GDFT_GPU_BACKEND_METAL and field_name in (
                "dgemm",
                "dsyrk",
                "dgemm_strided_batched",
            ):
                continue
            assert getattr(ops, field_name) not in (None, 0), (
                f"NULL vtable slot: {field_name}"
            )
    finally:
        gpu_lib.gdft_gpu_shutdown(dev)


def test_vtable_source_parity_cuda_hip_metal() -> None:
    hdr = (_REPO_ROOT / "include" / "gdft" / "gdft_gpu.h").read_text()
    m = re.search(
        r"typedef struct gdft_gpu_ops \{(.*?)\} gdft_gpu_ops;", hdr, re.DOTALL
    )
    assert m is not None
    slots = [
        a or b
        for a, b in re.findall(r"(?:int|void)\s*\(\*(\w+)\)|int\s+(\w+);", m.group(1))
    ]
    assert "dgemm" in slots and "dsyrk" in slots and "dgemm_strided_batched" in slots

    for rel, allowed_null in (
        ("src/gpu/cuda.cu", {"ozaki_dgemm", "ozaki_dsyrk"}),
        ("src/gpu/hip.hip", {"ozaki_dgemm", "ozaki_dsyrk"}),
        ("src/gpu/metal.m", {"dgemm", "dsyrk", "dgemm_strided_batched"}),
        (
            "src/gpu/cpu.c",
            {
                "graph_create",
                "graph_replay",
                "graph_destroy",
                "ozaki_dgemm",
                "ozaki_dsyrk",
            },
        ),
    ):
        src = (_REPO_ROOT / rel).read_text()
        vm = re.search(
            r"static const gdft_gpu_ops \w+\s*=\s*\{(.*?)\};", src, re.DOTALL
        )
        assert vm is not None, f"missing vtable in {rel}"
        entries = {
            k: v.strip() for k, v in re.findall(r"\.(\w+)\s*=\s*([^,\n]+)", vm.group(1))
        }
        for slot in slots:
            if slot not in allowed_null:
                assert slot in entries, f"{rel} missing vtable slot {slot}"
                assert entries[slot] != "NULL", f"{rel} has unexpected NULL for {slot}"

    # Verify zero hot-path cudaMalloc/hipMalloc in mp2_e2_reduce
    for rel, alloc_tok in (
        ("src/gpu/cuda.cu", "cudaMalloc"),
        ("src/gpu/hip.hip", "hipMalloc"),
    ):
        src = (_REPO_ROOT / rel).read_text()
        fn_m = re.search(
            r"static int \w+_mp2_e2_reduce\(.*?^\}", src, re.DOTALL | re.MULTILINE
        )
        assert fn_m is not None
        assert alloc_tok not in fn_m.group(0)
        assert "malloc(" not in fn_m.group(0)


@pytest.mark.parametrize(
    ("m", "n", "k", "ta", "tb", "alpha", "beta"),
    [
        (64, 64, 64, 0, 0, 1.0, 0.0),
        (128, 128, 128, 0, 1, 1.25, 0.5),
        (64, 128, 256, 1, 0, -0.75, 0.25),
        (256, 128, 320, 0, 0, 1.0, 0.0),
        (512, 512, 512, 0, 0, 1.0, 0.0),
    ],
)
def test_ozaki_dgemm_fp64_accuracy(
    gpu_lib: ctypes.CDLL,
    m: int,
    n: int,
    k: int,
    ta: int,
    tb: int,
    alpha: float,
    beta: float,
) -> None:
    dev = ctypes.c_void_p()
    assert (
        gpu_lib.gdft_gpu_init(_ffi.GDFT_GPU_BACKEND_AUTO, 0, ctypes.byref(dev))
        == _ffi.GDFT_GPU_OK
    )
    try:
        rng = np.random.default_rng(1000 + m * 7 + n * 3 + k)
        a_shape = (k, m) if ta else (m, k)
        b_shape = (n, k) if tb else (k, n)
        a = np.ascontiguousarray(rng.standard_normal(a_shape), dtype=np.float64)
        b = np.ascontiguousarray(rng.standard_normal(b_shape), dtype=np.float64)
        c0 = np.ascontiguousarray(rng.standard_normal((m, n)), dtype=np.float64)
        c = c0.copy()
        a_op = a.T if ta else a
        b_op = b.T if tb else b
        ref = alpha * (a_op @ b_op) + beta * c0
        calls = ctypes.c_int()
        rc = gpu_lib.gdft_gpu_ozaki_dgemm(
            dev,
            ta,
            tb,
            m,
            n,
            k,
            alpha,
            a.ctypes.data,
            a_shape[1],
            b.ctypes.data,
            b_shape[1],
            beta,
            c.ctypes.data,
            n,
            ctypes.byref(calls),
        )
        assert rc == _ffi.GDFT_GPU_OK
        assert calls.value > 0
        rel_err = float(np.linalg.norm(c - ref) / np.linalg.norm(ref))
        assert rel_err < 1e-13, f"rel_err={rel_err:.3e} exceeds 1e-13"
    finally:
        gpu_lib.gdft_gpu_shutdown(dev)


@pytest.mark.parametrize(
    ("n", "k", "uplo_lower", "trans", "alpha", "beta"),
    [
        (64, 64, 1, 0, 1.0, 0.0),
        (128, 192, 0, 1, 0.5, 0.25),
        (256, 256, 1, 0, 1.0, 0.0),
        (512, 512, 1, 0, 1.0, 0.0),
    ],
)
def test_ozaki_dsyrk_fp64_accuracy(
    gpu_lib: ctypes.CDLL,
    n: int,
    k: int,
    uplo_lower: int,
    trans: int,
    alpha: float,
    beta: float,
) -> None:
    dev = ctypes.c_void_p()
    assert (
        gpu_lib.gdft_gpu_init(_ffi.GDFT_GPU_BACKEND_AUTO, 0, ctypes.byref(dev))
        == _ffi.GDFT_GPU_OK
    )
    try:
        rng = np.random.default_rng(2000 + n * 5 + k)
        a_shape = (k, n) if trans else (n, k)
        a = np.ascontiguousarray(rng.standard_normal(a_shape), dtype=np.float64)
        c0 = np.ascontiguousarray(rng.standard_normal((n, n)), dtype=np.float64)
        c = c0.copy()
        a_op = a.T if trans else a
        ref_full = alpha * (a_op @ a_op.T) + beta * c0
        calls = ctypes.c_int()
        rc = gpu_lib.gdft_gpu_dsyrk_ozaki(
            dev,
            uplo_lower,
            trans,
            n,
            k,
            alpha,
            a.ctypes.data,
            a_shape[1],
            beta,
            c.ctypes.data,
            n,
            ctypes.byref(calls),
        )
        assert rc == _ffi.GDFT_GPU_OK
        assert calls.value > 0
        tri = np.tril if uplo_lower else np.triu
        rel_err = float(
            np.linalg.norm(tri(c) - tri(ref_full)) / np.linalg.norm(tri(ref_full))
        )
        assert rel_err < 1e-13, f"rel_err={rel_err:.3e} exceeds 1e-13"
    finally:
        gpu_lib.gdft_gpu_shutdown(dev)


def test_native_fp64_vtable_leaks(gpu_lib: ctypes.CDLL) -> None:
    # NONE backend supports native FP64 dgemm/dsyrk/dgemm_strided_batched
    dev = ctypes.c_void_p()
    assert (
        gpu_lib.gdft_gpu_init(_ffi.GDFT_GPU_BACKEND_NONE, 0, ctypes.byref(dev))
        == _ffi.GDFT_GPU_OK
    )
    try:
        rng = np.random.default_rng(7)
        a = np.ascontiguousarray(rng.standard_normal((16, 12)), dtype=np.float64)
        b = np.ascontiguousarray(rng.standard_normal((12, 10)), dtype=np.float64)
        c = np.zeros((16, 10), dtype=np.float64)
        ga, gb, gc = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        assert (
            gpu_lib.gdft_gpu_alloc(dev, a.nbytes, ctypes.byref(ga)) == _ffi.GDFT_GPU_OK
        )
        assert (
            gpu_lib.gdft_gpu_alloc(dev, b.nbytes, ctypes.byref(gb)) == _ffi.GDFT_GPU_OK
        )
        assert (
            gpu_lib.gdft_gpu_alloc(dev, c.nbytes, ctypes.byref(gc)) == _ffi.GDFT_GPU_OK
        )
        assert (
            gpu_lib.gdft_gpu_upload(dev, ga, a.ctypes.data, a.nbytes)
            == _ffi.GDFT_GPU_OK
        )
        assert (
            gpu_lib.gdft_gpu_upload(dev, gb, b.ctypes.data, b.nbytes)
            == _ffi.GDFT_GPU_OK
        )
        assert (
            gpu_lib.gdft_gpu_dgemm(
                dev, 0, 0, 16, 10, 12, 1.0, ga, 12, gb, 10, 0.0, gc, 10
            )
            == _ffi.GDFT_GPU_OK
        )
        assert (
            gpu_lib.gdft_gpu_download(dev, c.ctypes.data, gc, c.nbytes)
            == _ffi.GDFT_GPU_OK
        )
        rel_err = float(np.linalg.norm(c - (a @ b)) / np.linalg.norm(a @ b))
        assert rel_err < 1e-14
        gpu_lib.gdft_gpu_free(dev, ga)
        gpu_lib.gdft_gpu_free(dev, gb)
        gpu_lib.gdft_gpu_free(dev, gc)
        st = _ffi.gdft_gpu_stats()
        assert gpu_lib.gdft_gpu_get_stats(dev, ctypes.byref(st)) == _ffi.GDFT_GPU_OK
        assert st.active_alloc_bytes == 0
    finally:
        gpu_lib.gdft_gpu_shutdown(dev)

    # Repeated Ozaki calls reuse persistent workspace with zero growth
    dev2 = ctypes.c_void_p()
    assert (
        gpu_lib.gdft_gpu_init(_ffi.GDFT_GPU_BACKEND_AUTO, 0, ctypes.byref(dev2))
        == _ffi.GDFT_GPU_OK
    )
    try:
        rng = np.random.default_rng(99)
        a = np.ascontiguousarray(rng.standard_normal((128, 128)), dtype=np.float64)
        b = np.ascontiguousarray(rng.standard_normal((128, 128)), dtype=np.float64)
        c = np.zeros((128, 128), dtype=np.float64)
        calls = ctypes.c_int()
        assert (
            gpu_lib.gdft_gpu_ozaki_dgemm(
                dev2,
                0,
                0,
                128,
                128,
                128,
                1.0,
                a.ctypes.data,
                128,
                b.ctypes.data,
                128,
                0.0,
                c.ctypes.data,
                128,
                ctypes.byref(calls),
            )
            == _ffi.GDFT_GPU_OK
        )
        st1 = _ffi.gdft_gpu_stats()
        assert gpu_lib.gdft_gpu_get_stats(dev2, ctypes.byref(st1)) == _ffi.GDFT_GPU_OK
        for _ in range(5):
            assert (
                gpu_lib.gdft_gpu_ozaki_dgemm(
                    dev2,
                    0,
                    0,
                    128,
                    128,
                    128,
                    1.0,
                    a.ctypes.data,
                    128,
                    b.ctypes.data,
                    128,
                    0.0,
                    c.ctypes.data,
                    128,
                    ctypes.byref(calls),
                )
                == _ffi.GDFT_GPU_OK
            )
        st2 = _ffi.gdft_gpu_stats()
        assert gpu_lib.gdft_gpu_get_stats(dev2, ctypes.byref(st2)) == _ffi.GDFT_GPU_OK
        assert st2.peak_alloc_bytes == st1.peak_alloc_bytes
    finally:
        gpu_lib.gdft_gpu_shutdown(dev2)
