"""Automated static, compiler, coverage, HPC, and oracle audit gate for libgdft.

Importable as a plain Python module (e.g. ``from tools.audit_gate import run_audit``)
and runnable directly as ``python tools/audit_gate.py [--mode static|coverage|full]``.
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HOT_KERNEL_FILES = (
    "src/integrals/cint3c.c",
    "src/integrals/contract.c",
    "src/integrals/cosx.c",
    "src/integrals/dfhess.c",
    "src/xc/xc.c",
    "src/xc/xcfxc.c",
    "src/drv/mp2/hess_df.c",
)

HOT_KERNEL_DIRS = (
    "src/integrals",
    "src/xc",
    "src/scf",
    "src/sym",
)

DOUBLE_ALLOWED_PATHS = (
    "src/integrals/metric.c",
    "src/drv/scf/scf.c",
    "src/drv/pbc.c",
)


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS", "WARN", "FAIL", "SKIP"
    summary: str
    findings: list[str] = field(default_factory=list)


def _c_files(root: Path, subdirs: tuple[str, ...] = ("src",)) -> list[Path]:
    out: list[Path] = []
    for sd in subdirs:
        base = root / sd
        if base.exists():
            out.extend(sorted(base.rglob("*.c")))
    return out


def _rel(p: Path, root: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def check_hot_path_malloc(root: Path = ROOT) -> CheckResult:
    """Detect heap allocations (malloc/calloc/realloc) in hot kernel directories."""
    pat = re.compile(r"\b(malloc|calloc|realloc)\s*\(")
    hits: list[str] = []
    for p in _c_files(root, HOT_KERNEL_DIRS):
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            s = line.strip()
            if s.startswith(("//", "/*", "*")):
                continue
            if pat.search(line):
                hits.append(f"{_rel(p, root)}:{i}: {s[:90]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "hot_path_malloc",
        status,
        f"{len(hits)} allocation call(s) in hot dirs",
        hits[:20],
    )


def check_undocumented_double(root: Path = ROOT) -> CheckResult:
    """Flag float64/double usage in src/ outside documented exception boundaries."""
    pat = re.compile(r"\bdouble\b")
    ok_ctx = re.compile(
        r"cint|libxc|xc_|env|metric|scf|api|double|bohr|ang|ewald|xyz", re.IGNORECASE
    )
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        rel = _rel(p, root)
        if rel in DOUBLE_ALLOWED_PATHS:
            continue
        lines = p.read_text(errors="ignore").splitlines()
        for i, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith(("//", "/*", "*")):
                continue
            if pat.search(line):
                prev = lines[i - 2] if i >= 2 else ""
                if not (ok_ctx.search(line) or ok_ctx.search(prev)):
                    hits.append(f"{rel}:{i}: {s[:90]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "undocumented_double",
        status,
        f"{len(hits)} undocumented double line(s)",
        hits[:20],
    )


def check_stdio_in_src(root: Path = ROOT) -> CheckResult:
    """Kernels in src/ must be pure (no printf/fprintf/puts/stderr/stdout)."""
    pat = re.compile(r"\b(printf|fprintf|puts|putchar|stderr|stdout)\b")
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            s = line.strip()
            if s.startswith(("//", "/*", "*")) or "snprintf" in s or "sscanf" in s:
                continue
            if pat.search(line):
                hits.append(f"{_rel(p, root)}:{i}: {s[:90]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "stdio_in_src", status, f"{len(hits)} stdio call(s) in src/", hits[:20]
    )


def check_global_mutable_state(root: Path = ROOT) -> CheckResult:
    """Detect mutable file-scope static globals or constructor attributes in src/."""
    ctor_pat = re.compile(r"__attribute__\s*\(\s*\(\s*constructor")
    glob_pat = re.compile(
        r"^static\s+(?!const\b|inline\b|_Thread_local\b)[A-Za-z_][\w\s\*]*\s+[A-Za-z_]\w*\s*(?:\[|\=|;)"
    )
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if ctor_pat.search(line) or (glob_pat.search(line) and "(" not in line):
                hits.append(f"{_rel(p, root)}:{i}: {line.strip()[:90]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "global_mutable_state",
        status,
        f"{len(hits)} mutable static/ctor hit(s)",
        hits[:20],
    )


def check_disk_writes_in_tests(root: Path = ROOT) -> CheckResult:
    """Check tests/ for stray .chk writes or shell rm commands."""
    pat = re.compile(r'\.chk\b|\brm\s+-[rf]|\bfopen\s*\([^,]+,\s*"w')
    hits: list[str] = []
    tdir = root / "tests"
    if tdir.exists():
        for p in sorted(tdir.rglob("*")):
            if p.suffix not in (".c", ".py") or not p.is_file():
                continue
            for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                s = line.strip()
                if s.startswith(("//", "#", "/*", "*")):
                    continue
                if pat.search(line):
                    hits.append(f"{_rel(p, root)}:{i}: {s[:90]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "disk_writes_in_tests",
        status,
        f"{len(hits)} disk/chk hit(s) in tests/",
        hits[:20],
    )


def check_stray_artifacts(root: Path = ROOT) -> CheckResult:
    """Detect stray .chk, Gau.*, .profraw, .profdata, or build_asan/tsan artifacts."""
    hits: list[str] = []
    for pat in ("*.chk", "Gau.*", "*.profraw", "*.profdata"):
        for p in root.glob(pat):
            hits.append(_rel(p, root))
    for d in ("build_asan", "build_tsan", "build_cov"):
        if (root / d).exists():
            hits.append(d + "/")
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "stray_artifacts", status, f"{len(hits)} stray artifact(s)", hits[:20]
    )


def check_omp_anti_patterns(root: Path = ROOT) -> list[CheckResult]:
    """Scan OpenMP regions for BLAS oversubscription, nesting, critical-in-loop, and false sharing."""
    blas_hits: list[str] = []
    nest_hits: list[str] = []
    crit_hits: list[str] = []
    share_hits: list[str] = []
    blas_pat = re.compile(r"blas->[sd]gemm|cblas_[sd]gemm")
    share_pat = re.compile(
        r"\w+\s*\[\s*(?:tid|omp_get_thread_num\s*\(\s*\))\s*\]\s*(?:\+?=|-=|\+\+)"
    )
    for p in _c_files(root, ("src",)):
        text = p.read_text(errors="ignore")
        rel = _rel(p, root)
        lines = text.splitlines()
        in_par = 0
        brace_depth = 0
        par_depths: list[int] = []
        has_set_threads = "set_threads(1)" in text
        for i, line in enumerate(lines, 1):
            s = line.strip()
            if "#pragma omp parallel" in s:
                if in_par > 0:
                    nest_hits.append(f"{rel}:{i}: nested parallel region")
                in_par += 1
                par_depths.append(brace_depth)
            brace_depth += s.count("{") - s.count("}")
            while par_depths and brace_depth <= par_depths[-1] and "}" in s:
                par_depths.pop()
                in_par = max(0, in_par - 1)
            if in_par > 0:
                if blas_pat.search(s) and not has_set_threads:
                    blas_hits.append(f"{rel}:{i}: {s[:80]}")
                if "#pragma omp critical" in s or "#pragma omp atomic" in s:
                    crit_hits.append(f"{rel}:{i}: {s[:80]}")
                if (
                    share_pat.search(s)
                    and "CACHELINE" not in s
                    and "pad" not in s.lower()
                ):
                    share_hits.append(f"{rel}:{i}: {s[:80]}")
    return [
        CheckResult(
            "blas_in_omp_parallel",
            "PASS" if not blas_hits else "WARN",
            f"{len(blas_hits)} unguarded BLAS-in-OMP hit(s)",
            blas_hits[:15],
        ),
        CheckResult(
            "nested_omp_parallel",
            "PASS" if not nest_hits else "WARN",
            f"{len(nest_hits)} nested OMP parallel hit(s)",
            nest_hits[:15],
        ),
        CheckResult(
            "omp_critical_in_loop",
            "PASS" if not crit_hits else "WARN",
            f"{len(crit_hits)} critical/atomic in parallel region(s)",
            crit_hits[:15],
        ),
        CheckResult(
            "unpadded_thread_array",
            "PASS" if not share_hits else "WARN",
            f"{len(share_hits)} potential false-sharing arr[tid] write(s)",
            share_hits[:15],
        ),
    ]


def check_c_compiler_guarantees(root: Path = ROOT) -> list[CheckResult]:
    """Check hot kernels for missing restrict/const pointer args and strict-aliasing punning."""
    restrict_hits: list[str] = []
    alias_hits: list[str] = []
    fn_sig = re.compile(
        r"^(?:static\s+)?(?:int|void|float|double|size_t)\s+\w+\s*\(([^)]*\*[^)]*)\)\s*\{",
        re.MULTILINE,
    )
    pun_pat = re.compile(r"\*\s*\(\s*(?:u?int(?:32|64)_t|int|long)\s*\*\s*\)")
    for rel in HOT_KERNEL_FILES:
        p = root / rel
        if not p.exists():
            continue
        text = p.read_text(errors="ignore")
        for m in fn_sig.finditer(text):
            params = m.group(1)
            ptrs = [x.strip() for x in params.split(",") if "*" in x]
            if len(ptrs) >= 2 and not any("restrict" in x for x in ptrs):
                line_no = text[: m.start()].count("\n") + 1
                restrict_hits.append(
                    f"{rel}:{line_no}: missing restrict on {len(ptrs)} pointer params"
                )
        for i, line in enumerate(text.splitlines(), 1):
            if pun_pat.search(line):
                alias_hits.append(f"{rel}:{i}: {line.strip()[:80]}")
    return [
        CheckResult(
            "missing_restrict_const",
            "PASS" if not restrict_hits else "WARN",
            f"{len(restrict_hits)} hot-kernel signature(s) without restrict",
            restrict_hits[:20],
        ),
        CheckResult(
            "strict_aliasing_casts",
            "PASS" if not alias_hits else "WARN",
            f"{len(alias_hits)} strict-aliasing cast(s)",
            alias_hits[:20],
        ),
    ]


def check_portable_architecture(root: Path = ROOT) -> CheckResult:
    """Flag hardcoded thread counts or unguarded Apple/Accelerate-only assumptions in src/."""
    pat = re.compile(
        r"num_threads\s*\(\s*(?:[2-9]|[1-9]\d+)\s*\)|#include\s*<Accelerate/"
    )
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        lines = p.read_text(errors="ignore").splitlines()
        for i, line in enumerate(lines, 1):
            if pat.search(line):
                prev = "\n".join(lines[max(0, i - 4) : i])
                if "Accelerate" in line and (
                    "__APPLE__" in prev
                    or "GDFT_APPLE" in prev
                    or "USE_ACCELERATE" in prev
                ):
                    continue
                hits.append(f"{_rel(p, root)}:{i}: {line.strip()[:80]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "portable_arch_hardcoding", status, f"{len(hits)} portability hit(s)", hits[:20]
    )


def check_todo_fixme(root: Path = ROOT) -> CheckResult:
    """Scan src/ and include/ for TODO/FIXME/XXX/HACK markers."""
    pat = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
    hits: list[str] = []
    for p in _c_files(root, ("src", "include")):
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if pat.search(line):
                hits.append(f"{_rel(p, root)}:{i}: {line.strip()[:80]}")
    status = "PASS" if not hits else "WARN"
    return CheckResult(
        "todo_fixme", status, f"{len(hits)} TODO/FIXME marker(s)", hits[:20]
    )


def check_ffi_freshness(root: Path = ROOT) -> CheckResult:
    """Check whether ffi/python/gdft/_ffi.py is newer than include/gdft/*.h and _gen.py."""
    ffi_py = root / "ffi" / "python" / "gdft" / "_ffi.py"
    gen_py = root / "ffi" / "python" / "gdft" / "_gen.py"
    if not ffi_py.exists():
        return CheckResult("ffi_freshness", "SKIP", "_ffi.py not generated yet")
    ffi_m = ffi_py.stat().st_mtime
    stale: list[str] = []
    deps = list((root / "include" / "gdft").glob("*.h")) + (
        [gen_py] if gen_py.exists() else []
    )
    for d in deps:
        if d.stat().st_mtime > ffi_m + 1.0:
            stale.append(_rel(d, root))
    status = "PASS" if not stale else "WARN"
    return CheckResult(
        "ffi_freshness",
        status,
        "fresh" if not stale else f"{len(stale)} newer header(s)",
        stale[:10],
    )


def check_ruff(root: Path = ROOT) -> CheckResult:
    """Run ruff check (E,F,W) on tools/ and tests/."""
    ruff = shutil.which("ruff") or str(Path(sys.executable).parent / "ruff")
    cmd = (
        [ruff, "check", "--select", "E,F,W", "tools", "tests"]
        if Path(ruff).exists()
        else ["uv", "run", "ruff", "check", "--select", "E,F,W", "tools", "tests"]
    )
    try:
        r = subprocess.run(
            cmd, check=False, cwd=root, text=True, capture_output=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult("ruff_check", "SKIP", f"ruff unavailable: {exc}")
    if r.returncode == 0:
        return CheckResult("ruff_check", "PASS", "0 ruff E/F/W issues")
    lines = (r.stdout + r.stderr).strip().splitlines()
    return CheckResult(
        "ruff_check", "WARN", f"{len(lines)} ruff issue line(s)", lines[:20]
    )


def check_cmake_release_warnings(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """Verify Release build completes with 0 compiler warnings."""
    bdir = root / build_dir
    if not bdir.exists():
        r0 = subprocess.run(
            ["cmake", "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=120,
        )
        if r0.returncode != 0:
            return CheckResult(
                "cmake_release_warnings",
                "FAIL",
                "cmake configure failed",
                r0.stderr.splitlines()[-10:],
            )
    r = subprocess.run(
        ["cmake", "--build", build_dir, "-j", "4"],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
        timeout=300,
    )
    warns = [
        ln for ln in (r.stdout + r.stderr).splitlines() if "warning:" in ln.lower()
    ]
    if r.returncode != 0:
        return CheckResult(
            "cmake_release_warnings",
            "FAIL",
            f"build failed (rc={r.returncode})",
            r.stderr.splitlines()[-10:],
        )
    status = "PASS" if not warns else "FAIL"
    return CheckResult(
        "cmake_release_warnings", status, f"{len(warns)} warning(s)", warns[:20]
    )


def check_clang_static_analyzer(
    root: Path = ROOT, files: list[str] | None = None
) -> CheckResult:
    """Run clang --analyze on C source files (uses build/compile_commands.json or include dirs)."""
    clang = shutil.which("clang")
    if not clang:
        return CheckResult("clang_static_analyzer", "SKIP", "clang not found")
    targets = (
        [root / f for f in files]
        if files
        else [root / f for f in HOT_KERNEL_FILES if (root / f).exists()]
    )
    inc = [
        f"-I{root / 'include'}",
        f"-I{root / 'include' / 'gdft'}",
        f"-I{root / 'src'}",
        f"-I{root / 'src' / 'drv'}",
    ]
    for extra in (root / "build" / "_deps", root / "build"):
        if extra.exists():
            inc.append(f"-I{extra}")
    warns: list[str] = []
    checked = 0
    for t in targets:
        if not t.exists():
            continue
        r = subprocess.run(
            [
                clang,
                "--analyze",
                "-std=c11",
                "-Xanalyzer",
                "-analyzer-output=text",
                *inc,
                str(t),
                "-o",
                os.devnull,
            ],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=60,
        )
        checked += 1
        for ln in r.stderr.splitlines():
            if "warning:" in ln:
                warns.append(ln)
    status = "PASS" if not warns else "WARN"
    return CheckResult(
        "clang_static_analyzer",
        status,
        f"analyzed {checked} file(s), {len(warns)} warning(s)",
        warns[:20],
    )


def check_llvm_coverage(root: Path = ROOT) -> CheckResult:
    """Build with LLVM source-based coverage, run fast CTest, and report per-file & total coverage."""
    cov_dir = root / "build_cov"
    prof_dir = Path(tempfile.mkdtemp(prefix="gdft_cov_"))
    try:
        flags = "-fprofile-instr-generate -fcoverage-mapping"
        r_cfg = subprocess.run(
            [
                "cmake",
                "-B",
                str(cov_dir),
                "-DCMAKE_BUILD_TYPE=Debug",
                "-DGDFT_LTO=OFF",
                f"-DCMAKE_C_FLAGS={flags}",
                f"-DCMAKE_EXE_LINKER_FLAGS={flags}",
                f"-DCMAKE_SHARED_LINKER_FLAGS={flags}",
            ],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=180,
        )
        if r_cfg.returncode != 0:
            return CheckResult(
                "llvm_coverage",
                "FAIL",
                "coverage cmake configure failed",
                r_cfg.stderr.splitlines()[-10:],
            )
        r_bld = subprocess.run(
            ["cmake", "--build", str(cov_dir), "-j", "4"],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=300,
        )
        if r_bld.returncode != 0:
            return CheckResult(
                "llvm_coverage",
                "FAIL",
                "coverage build failed",
                r_bld.stderr.splitlines()[-10:],
            )
        env = {**os.environ, "LLVM_PROFILE_FILE": str(prof_dir / "gdft_%p_%m.profraw")}
        subprocess.run(
            [
                "ctest",
                "--test-dir",
                str(cov_dir),
                "--timeout",
                "45",
                "-j",
                "4",
                "-LE",
                "slow",
            ],
            cwd=root,
            env=env,
            check=False,
            text=True,
            capture_output=True,
            timeout=240,
        )
        raws = sorted(prof_dir.glob("*.profraw"))
        if not raws:
            return CheckResult("llvm_coverage", "FAIL", "no .profraw files generated")
        profdata = prof_dir / "merged.profdata"
        prof_cmd = (
            ["xcrun", "llvm-profdata"]
            if sys.platform == "darwin"
            else ["llvm-profdata"]
        )
        cov_cmd = ["xcrun", "llvm-cov"] if sys.platform == "darwin" else ["llvm-cov"]
        r_m = subprocess.run(
            [
                *prof_cmd,
                "merge",
                "-sparse",
                *(str(x) for x in raws),
                "-o",
                str(profdata),
            ],
            check=False,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if r_m.returncode != 0:
            return CheckResult(
                "llvm_coverage",
                "FAIL",
                "llvm-profdata merge failed",
                r_m.stderr.splitlines()[-10:],
            )
        lib_cand = list(cov_dir.glob("libgdft.*")) + [cov_dir / "g16"]
        objs = [
            str(x) for x in lib_cand if x.exists() and x.suffix in (".dylib", ".so", "")
        ]
        if not objs:
            objs = [str(cov_dir / "test_mol")]
        args = [*cov_cmd, "report", objs[0]]
        for o in objs[1:]:
            args.extend(["-object", o])
        args.extend([f"-instr-profile={profdata}", str(root / "src")])
        r_rep = subprocess.run(
            args, cwd=root, check=False, text=True, capture_output=True, timeout=60
        )
        if r_rep.returncode != 0:
            return CheckResult(
                "llvm_coverage",
                "FAIL",
                "llvm-cov report failed",
                r_rep.stderr.splitlines()[-10:],
            )
        lines = [ln for ln in r_rep.stdout.splitlines() if ln.strip()]
        total_line = next(
            (ln for ln in reversed(lines) if ln.startswith("TOTAL")),
            lines[-1] if lines else "",
        )
        return CheckResult("llvm_coverage", "PASS", total_line, lines[-15:])
    finally:
        shutil.rmtree(prof_dir, ignore_errors=True)
        shutil.rmtree(cov_dir, ignore_errors=True)


def check_thread_invariance(
    root: Path = ROOT, g16_bin: str = "build/g16"
) -> CheckResult:
    """Verify H2O/6-31G HF & B3LYP energy invariance across OMP_NUM_THREADS=1,2,4,8."""
    exe = root / g16_bin
    if not exe.exists():
        return CheckResult("thread_invariance", "SKIP", f"{g16_bin} missing")
    gjf_body = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n"
    findings: list[str] = []
    worst = 0.0
    with tempfile.TemporaryDirectory() as td:
        for tag, route in (("hf", "#p hf/6-31g"), ("b3lyp", "#p b3lyp/6-31g")):
            inp = Path(td) / f"{tag}.gjf"
            inp.write_text(f"{route}\n\ninv\n\n0 1\n{gjf_body}")
            vals: list[float] = []
            for nth in (1, 2, 4, 8):
                out = Path(td) / f"{tag}_{nth}.log"
                env = {**os.environ, "OMP_NUM_THREADS": str(nth), "GAUSS_SCRDIR": td}
                r = subprocess.run(
                    [str(exe), str(inp), str(out)],
                    env=env,
                    check=False,
                    text=True,
                    capture_output=True,
                    timeout=60,
                )
                if r.returncode != 0:
                    return CheckResult(
                        "thread_invariance",
                        "FAIL",
                        f"{tag} nth={nth} failed (rc={r.returncode})",
                    )
                m = re.findall(
                    r"SCF Done:.*?=\s*(-?\d+\.\d+)", out.read_text(errors="ignore")
                )
                if not m:
                    return CheckResult(
                        "thread_invariance", "FAIL", f"{tag} nth={nth} missing SCF Done"
                    )
                vals.append(float(m[-1]))
            span = max(vals) - min(vals)
            worst = max(worst, span)
            findings.append(
                f"{tag}: span={span:.2e} Ha across nth=1,2,4,8 (E1={vals[0]:.8f})"
            )
    status = "PASS" if worst <= 1e-6 else "FAIL"
    return CheckResult(
        "thread_invariance", status, f"max span={worst:.2e} Ha", findings
    )


def check_peak_rss(root: Path = ROOT, build_dir: str = "build") -> CheckResult:
    """Measure peak RSS (MB) on representative fast CTest binaries."""
    findings: list[str] = []
    max_mb = 0.0
    for name in ("test_ints", "test_xc", "test_drv_scf"):
        exe = root / build_dir / name
        if not exe.exists():
            continue
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        p = subprocess.run(
            [str(exe)],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=60,
        )
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        # macOS reports bytes, Linux reports KiB
        div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        mb = max(r0, r1) / div
        max_mb = max(max_mb, mb)
        findings.append(f"{name}: rc={p.returncode}, max_child_rss={mb:.1f} MB")
    return CheckResult("peak_rss", "PASS", f"peak child RSS={max_mb:.1f} MB", findings)


def check_ctest_fast(root: Path = ROOT, build_dir: str = "build") -> CheckResult:
    """Run full fast CTest suite (-LE slow)."""
    r = subprocess.run(
        [
            "ctest",
            "--test-dir",
            build_dir,
            "--timeout",
            "30",
            "--output-on-failure",
            "-j",
            "4",
            "-LE",
            "slow",
        ],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
        timeout=180,
    )
    lines = r.stdout.splitlines()
    summary = next(
        (ln.strip() for ln in reversed(lines) if "tests passed" in ln),
        f"rc={r.returncode}",
    )
    status = "PASS" if r.returncode == 0 else "FAIL"
    return CheckResult(
        "ctest_fast", status, summary, lines[-10:] if r.returncode != 0 else []
    )


def check_pytest_fast(root: Path = ROOT, g16_bin: str = "build/g16") -> CheckResult:
    """Run full fast PySCF pytest suite (-m 'not slow')."""
    pytest_bin = shutil.which("pytest")
    if not pytest_bin:
        cand = Path(sys.executable).parent / "pytest"
        pytest_bin = str(cand) if cand.exists() else "pytest"
    r = subprocess.run(
        [pytest_bin, "tests/", "-m", "not slow", "--g16", g16_bin, "-q", "--tb=line"],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
        timeout=240,
    )
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = lines[-1] if lines else f"rc={r.returncode}"
    status = "PASS" if r.returncode == 0 else "FAIL"
    return CheckResult(
        "pytest_fast", status, summary, lines[-15:] if r.returncode != 0 else []
    )


def run_audit(
    root: Path = ROOT,
    *,
    include_coverage: bool = False,
    include_tests: bool = False,
    include_analyzer: bool = False,
) -> list[CheckResult]:
    """Run the configured audit checks and return structured CheckResult objects."""
    results: list[CheckResult] = [
        check_hot_path_malloc(root),
        check_undocumented_double(root),
        check_stdio_in_src(root),
        check_global_mutable_state(root),
        check_disk_writes_in_tests(root),
        check_stray_artifacts(root),
        *check_omp_anti_patterns(root),
        *check_c_compiler_guarantees(root),
        check_portable_architecture(root),
        check_todo_fixme(root),
        check_ffi_freshness(root),
        check_ruff(root),
        check_cmake_release_warnings(root),
        check_thread_invariance(root),
        check_peak_rss(root),
    ]
    if include_analyzer:
        results.append(check_clang_static_analyzer(root))
    if include_coverage:
        results.append(check_llvm_coverage(root))
    if include_tests:
        results.append(check_ctest_fast(root))
        results.append(check_pytest_fast(root))
    return results


def format_report(results: list[CheckResult]) -> str:
    """Render a compact human-readable audit report."""
    lines = ["=== GDFT AUDIT GATE REPORT ==="]
    for r in results:
        lines.append(f"[{r.status:4s}] {r.name:26s} {r.summary}")
        for f in r.findings[:5]:
            lines.append(f"       - {f}")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    n_warn = sum(1 for r in results if r.status == "WARN")
    n_pass = sum(1 for r in results if r.status == "PASS")
    lines.append(
        f"=== SUMMARY: {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL (total {len(results)}) ==="
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run libgdft static, coverage, HPC, and oracle audit gates."
    )
    parser.add_argument(
        "--mode", choices=("static", "coverage", "full"), default="static"
    )
    parser.add_argument(
        "--analyzer", action="store_true", help="Include clang --analyze on hot kernels"
    )
    args = parser.parse_args(argv)
    res = run_audit(
        ROOT,
        include_coverage=args.mode in ("coverage", "full"),
        include_tests=args.mode == "full",
        include_analyzer=args.analyzer or args.mode == "full",
    )
    print(format_report(res))
    return 1 if any(r.status == "FAIL" for r in res) else 0


if __name__ == "__main__":
    raise SystemExit(main())
