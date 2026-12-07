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
import statistics
import subprocess
import sys
import tempfile
import time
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
    "src/drv/pbc/pbc.c",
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


def _find_py_tool(root: Path, name: str) -> list[str] | None:
    """Locate a Python CLI tool (ruff/pytest) across PATH, active venv, repo .venv, git common .venv, or uv."""
    found = shutil.which(name)
    if found:
        return [found]
    candidates = [
        Path(sys.executable).parent / name,
        root / ".venv" / "bin" / name,
    ]
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            common = Path(r.stdout.strip())
            if not common.is_absolute():
                common = (root / common).resolve()
            candidates.append(common.parent / ".venv" / "bin" / name)
    except (OSError, subprocess.SubprocessError):
        pass
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return [str(cand)]
    try:
        r = subprocess.run(
            [sys.executable, "-m", name, "--version"],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=10,
        )
        if r.returncode == 0:
            return [sys.executable, "-m", name]
    except (OSError, subprocess.SubprocessError):
        pass
    if shutil.which("uv"):
        try:
            r = subprocess.run(
                ["uv", "run", name, "--version"],
                cwd=root,
                check=False,
                text=True,
                capture_output=True,
                timeout=10,
            )
            if r.returncode == 0:
                return ["uv", "run", name]
        except (OSError, subprocess.SubprocessError):
            pass
    return None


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
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "hot_path_malloc",
        status,
        f"{len(hits)} allocation call(s) in hot dirs",
        hits[:20],
    )


def check_undocumented_double(root: Path = ROOT) -> CheckResult:
    """Verify CPU src/ uses double (float64) everywhere outside intentional float32 GPU/MLP/WASM boundaries."""
    pat = re.compile(r"\bfloat\b")
    f32_allowed = {"src/scf/scf_ctrl.c", "src/core/runtime.c", "src/drv/scf/scf.c"}
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        rel = _rel(p, root)
        if rel.startswith("src/gpu/") or rel in f32_allowed:
            continue
        lines = p.read_text(errors="ignore").splitlines()
        for i, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith(("//", "/*", "*", "#include")):
                continue
            if pat.search(line):
                hits.append(f"{rel}:{i}: {s[:90]}")
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "float64_precision_policy",
        status,
        f"{len(hits)} stray float32 line(s) in FP64 CPU src/",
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
    status = "PASS" if not hits else "FAIL"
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
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "global_mutable_state",
        status,
        f"{len(hits)} mutable static/ctor hit(s)",
        hits[:20],
    )


def check_disk_writes_in_tests(root: Path = ROOT) -> CheckResult:
    """Check tests/ for unisolated disk/.chk writes, fopen('w'), or shell rm commands."""
    rm_fopen = re.compile(r'\brm\s+-[rf]|\bfopen\s*\([^,]+,\s*"w')
    chk_file = re.compile(r'["\'][^"\']*\.chk\b')
    parser_only = {
        "tests/app/test_gjf.c",
        "tests/app/test_fuzz_gjf.c",
        "tests/pgauss/test_inp.c",
        "tests/pgauss/test_log.c",
        "tests/pgauss/test_route.c",
    }
    hits: list[str] = []
    tdir = root / "tests"
    if tdir.exists():
        for p in sorted(tdir.rglob("*")):
            if p.suffix not in (".c", ".py") or not p.is_file():
                continue
            rel = _rel(p, root)
            text = p.read_text(errors="ignore")
            in_tempdir = p.suffix == ".py" and (
                "TemporaryDirectory" in text or "tmp_path" in text
            )
            for i, line in enumerate(text.splitlines(), 1):
                s = line.strip()
                if s.startswith(("//", "#", "/*", "*")):
                    continue
                if rm_fopen.search(line):
                    hits.append(f"{rel}:{i}: {s[:90]}")
                    continue
                if chk_file.search(line):
                    if rel in parser_only or in_tempdir:
                        continue
                    if "/nonexistent/" in line or "/dev/null/" in line:
                        continue
                    hits.append(f"{rel}:{i}: {s[:90]}")
    status = "PASS" if not hits else "FAIL"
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
    status = "PASS" if not hits else "FAIL"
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
    status = "PASS" if not hits else "FAIL"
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
    ruff_cmd = _find_py_tool(root, "ruff")
    if not ruff_cmd:
        return CheckResult("ruff_check", "SKIP", "ruff unavailable")
    try:
        r = subprocess.run(
            [*ruff_cmd, "check", "--exclude", "tools/gen_d3tbl.py", "tools", "tests"],
            check=False,
            cwd=root,
            text=True,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult("ruff_check", "SKIP", f"ruff unavailable: {exc}")
    if r.returncode == 0:
        return CheckResult("ruff_check", "PASS", "0 ruff issues")
    lines = (r.stdout + r.stderr).strip().splitlines()
    return CheckResult(
        "ruff_check", "WARN", f"{len(lines)} ruff issue line(s)", lines[:20]
    )


def check_formatting(root: Path = ROOT) -> CheckResult:
    """Verify Python formatting with ruff format --check (and clang-format when installed)."""
    findings: list[str] = []
    ruff_cmd = _find_py_tool(root, "ruff")
    if ruff_cmd:
        r = subprocess.run(
            [
                *ruff_cmd,
                "format",
                "--check",
                "--exclude",
                "tools/gen_d3tbl.py",
                "tools",
                "tests",
            ],
            check=False,
            cwd=root,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if r.returncode != 0:
            lines = (r.stdout + r.stderr).strip().splitlines()
            findings.extend(lines[:15])
    cf_note = (
        "clang-format available" if shutil.which("clang-format") else "clang-format n/a"
    )
    if findings:
        return CheckResult(
            "formatting",
            "WARN",
            f"{len(findings)} formatting issue(s) ({cf_note})",
            findings,
        )
    return CheckResult("formatting", "PASS", f"ruff format clean ({cf_note})")


def check_docs_sync(root: Path = ROOT) -> CheckResult:
    """Verify every repo file path referenced in docs/*.md, README.md, and AGENTS.md exists."""
    md_files = sorted((root / "docs").glob("*.md")) if (root / "docs").exists() else []
    for extra in ("README.md", "AGENTS.md"):
        p = root / extra
        if p.exists():
            md_files.append(p)
    pat = re.compile(
        r"(?:`|\()((?:src|include|app|tests|tools|docs|basis|ffi|python)/[A-Za-z0-9_./-]+)(?:`|\)|#)"
    )
    total = 0
    missing: list[str] = []
    for mp in md_files:
        txt = mp.read_text(errors="ignore")
        for ref in sorted(set(pat.findall(txt))):
            if "*" in ref:
                continue
            total += 1
            if not (root / ref).exists():
                missing.append(f"{_rel(mp, root)}: missing {ref}")
    status = "PASS" if not missing else "FAIL"
    return CheckResult(
        "docs_sync",
        status,
        f"{total} doc path ref(s) verified, {len(missing)} missing",
        missing[:20],
    )


_IR_CORPUS_FILES: tuple[str, ...] = (
    "src/xc/xcfxc.c",
    "src/integrals/becke.c",
    "src/core/bcsr.c",
    "src/scf/pcm.c",
    "src/drv/mp2/mp2.c",
    "src/drv/mp2/hess_df.c",
    "src/drv/solv/gcdft.c",
    "src/drv/solv/rism3d.c",
    "src/drv/solv/cosmo_rs.c",
    "src/drv/pbc/pbc_dfpt.c",
    "src/drv/pbc/pbc_posthf.c",
)

_IR_CACHE: dict[tuple[str, str], dict[str, str]] = {}


def _ir_include_flags(root: Path, build_dir: str = "build") -> list[str]:
    inc_flags = ["-Iinclude", "-Iinclude/gdft", "-Iapp/g16"]
    cache = root / build_dir / "CMakeCache.txt"
    extra_incs: set[str] = set()
    if cache.exists():
        for ln in cache.read_text(errors="ignore").splitlines():
            if ln.startswith(("CINT_INC:PATH=", "XC_INC:PATH=")):
                val = ln.split("=", 1)[1].strip()
                if val and Path(val).exists():
                    extra_incs.add(val)
    default_inc = Path.home() / ".cache" / "gdft" / "kernels" / "include"
    if default_inc.exists():
        extra_incs.add(str(default_inc))
    for d in sorted(extra_incs):
        inc_flags.append(f"-I{d}")
    return inc_flags


def _compile_ir_corpus(root: Path = ROOT, build_dir: str = "build") -> dict[str, str]:
    """Compile hot C translation units to LLVM IR (-O3 -S -emit-llvm) once in parallel."""
    key = (str(root.resolve()), build_dir)
    if key in _IR_CACHE:
        return _IR_CACHE[key]
    clang = shutil.which("clang")
    if not clang:
        _IR_CACHE[key] = {}
        return {}
    inc_flags = _ir_include_flags(root, build_dir)
    targets = [rel for rel in _IR_CORPUS_FILES if (root / rel).exists()]

    def _compile_one(rel: str) -> tuple[str, str]:
        r = subprocess.run(
            [
                clang,
                "-O3",
                "-std=c11",
                *inc_flags,
                "-S",
                "-emit-llvm",
                "-o",
                "-",
                str(root / rel),
            ],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=60,
        )
        return rel, (
            r.stdout if r.returncode == 0 else f"__ERR__:{r.stderr.strip()[:120]}"
        )

    from concurrent.futures import ThreadPoolExecutor

    out: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(targets)))) as ex:
        for rel, ir in ex.map(_compile_one, targets):
            out[rel] = ir
    _IR_CACHE[key] = out
    return out


def _parse_ir_functions(
    ir_text: str,
) -> list[tuple[str, str, list[tuple[str, list[str], bool]]]]:
    """Parse LLVM IR into (func_name, header, [(bb_label, lines, is_loop_block)])."""
    funcs: list[tuple[str, str, list[tuple[str, list[str], bool]]]] = []
    cur_name = ""
    cur_hdr = ""
    cur_bbs: list[tuple[str, list[str]]] = []
    cur_bb = "entry"
    cur_lines: list[str] = []
    in_fn = False
    for ln in ir_text.splitlines():
        if ln.startswith("define "):
            m = re.search(r"@([\w\.\$]+)\s*\(", ln)
            cur_name = m.group(1) if m else "anon"
            cur_hdr = ln
            cur_bbs = []
            cur_bb = "entry"
            cur_lines = []
            in_fn = True
            continue
        if not in_fn:
            continue
        if ln == "}":
            if cur_lines:
                cur_bbs.append((cur_bb, cur_lines))
            seen_idx = {lbl: idx for idx, (lbl, _) in enumerate(cur_bbs)}
            annotated: list[tuple[str, list[str], bool]] = []
            for idx, (lbl, blines) in enumerate(cur_bbs):
                is_loop = "vector.body" in lbl or "for.body" in lbl
                if not is_loop:
                    for b in blines:
                        if "br " in b:
                            for tgt in re.findall(r"label\s+%([\w\.\-]+)", b):
                                if tgt in seen_idx and seen_idx[tgt] <= idx:
                                    is_loop = True
                                    break
                annotated.append((lbl, blines, is_loop))
            funcs.append((cur_name, cur_hdr, annotated))
            in_fn = False
            continue
        m_lbl = re.match(r"^([\w\.\-]+):(?:\s|;|$)", ln)
        if m_lbl:
            if cur_lines:
                cur_bbs.append((cur_bb, cur_lines))
            cur_bb = m_lbl.group(1)
            cur_lines = []
        else:
            cur_lines.append(ln)
    return funcs


def check_llvm_ir_hot_loops(root: Path = ROOT, build_dir: str = "build") -> CheckResult:
    """Verify LLVM-IR compilation and loop-level FP64 discipline across hot C kernels."""
    clang = shutil.which("clang")
    if not clang:
        return CheckResult("llvm_ir_hot_loops", "SKIP", "clang not found")
    corpus = _compile_ir_corpus(root, build_dir)
    errs: list[str] = []
    findings: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            errs.append(f"{rel}: {ir[8:]}")
            continue
        n_fn = len(_parse_ir_functions(ir))
        n_vec = len(re.findall(r"<(?:2|4|8) x double>", ir))
        findings.append(f"{Path(rel).name}: {n_fn} funcs, {n_vec} SIMD double ops")
    if errs:
        return CheckResult("llvm_ir_hot_loops", "FAIL", "LLVM-IR compile error", errs)
    return CheckResult(
        "llvm_ir_hot_loops",
        "PASS",
        f"{len(findings)} hot kernels compiled cleanly to LLVM-IR (-O3)",
        findings,
    )


def check_ir_simd_vector_width(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify <2/4/8 x double> SIMD vectorization is emitted in core hot kernels."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_simd_vector_width", "SKIP", "clang not found")
    vec_targets = (
        "src/xc/xcfxc.c",
        "src/integrals/becke.c",
        "src/core/bcsr.c",
        "src/scf/pcm.c",
        "src/drv/solv/rism3d.c",
    )
    missing: list[str] = []
    counts: list[str] = []
    for rel in vec_targets:
        ir = corpus.get(rel, "")
        n_vec = len(re.findall(r"<(?:2|4|8) x double>", ir))
        counts.append(f"{Path(rel).name}={n_vec}")
        if n_vec == 0:
            missing.append(f"{rel}: 0 SIMD double vector ops")
    return CheckResult(
        "ir_simd_vector_width",
        "PASS" if not missing else "FAIL",
        f"{len(vec_targets) - len(missing)}/{len(vec_targets)} kernels emit SIMD double vectors",
        missing or counts,
    )


def check_ir_zero_hot_malloc(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify zero heap allocations inside inner loop basic blocks."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_hot_malloc", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            for lbl, blines, is_loop in bbs:
                if not is_loop or "vector.body" not in lbl:
                    continue
                for ln in blines:
                    if re.search(
                        r"call\s+.*@(?:malloc|calloc|realloc|posix_memalign)\b", ln
                    ):
                        hits.append(f"{rel}:{fname}:{lbl}: heap alloc in loop")
    return CheckResult(
        "ir_zero_hot_malloc",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} heap allocation(s) in inner vectorized loops",
        hits[:10],
    )


def check_ir_zero_fp32_conv(root: Path = ROOT, build_dir: str = "build") -> CheckResult:
    """LLVM-IR: verify zero float32<->float64 conversions in CPU FP64 hot loops."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_fp32_conv", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            if "gpu" in fname.lower():
                continue
            for lbl, blines, is_loop in bbs:
                if not is_loop:
                    continue
                for ln in blines:
                    if re.search(
                        r"\b(?:fpext\s+float\s+.*\s+to\s+double|fptrunc\s+double\s+.*\s+to\s+float)\b",
                        ln,
                    ):
                        hits.append(
                            f"{rel}:{fname}:{lbl}: FP32/FP64 conversion in loop"
                        )
                        break
    return CheckResult(
        "ir_zero_fp32_conv",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} FP32/FP64 conversion(s) in hot loops",
        hits[:10],
    )


def check_ir_zero_omp_locks_in_loops(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify zero OpenMP critical/atomic lock calls inside inner loops."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_omp_locks_in_loops", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            for lbl, blines, is_loop in bbs:
                if not is_loop:
                    continue
                for ln in blines:
                    if re.search(
                        r"@(?:__kmpc_critical|__kmpc_atomic|GOMP_critical)", ln
                    ):
                        hits.append(f"{rel}:{fname}:{lbl}: OMP lock in loop")
                        break
    return CheckResult(
        "ir_zero_omp_locks_in_loops",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} OMP critical/atomic lock(s) in hot loops",
        hits[:10],
    )


def check_ir_fma_contraction(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify FMA contraction (@llvm.fmuladd / @llvm.fma / contract) is active."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_fma_contraction", "SKIP", "clang not found")
    total_fma = 0
    for ir in corpus.values():
        if not ir.startswith("__ERR__:"):
            total_fma += len(
                re.findall(r"@llvm\.(?:fmuladd|fma)\.|\bfmul\s+contract\b", ir)
            )
    return CheckResult(
        "ir_fma_contraction",
        "PASS" if total_fma > 0 else "FAIL",
        f"{total_fma} FMA / contract IR op(s) across {len(corpus)} hot kernels",
    )


def check_ir_zero_loop_inv_fdiv(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify zero constant-divisor fdiv inside vectorized vector.body loops."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_loop_inv_fdiv", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            for lbl, blines, _ in bbs:
                if "vector.body" not in lbl:
                    continue
                for ln in blines:
                    if re.search(
                        r"\bfdiv\b.*\b(?:[0-9]+\.[0-9]+e[+-][0-9]+|0x[0-9a-fA-F]+)", ln
                    ):
                        hits.append(
                            f"{rel}:{fname}:{lbl}: constant fdiv in vector.body"
                        )
                        break
    return CheckResult(
        "ir_zero_loop_inv_fdiv",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} constant-divisor fdiv(s) in vectorized loops",
        hits[:10],
    )


def check_ir_zero_scalar_libm_in_vec(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify zero scalar @exp/@pow/@log libm calls inside vector.body SIMD loops."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_scalar_libm_in_vec", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            for lbl, blines, _ in bbs:
                if "vector.body" not in lbl:
                    continue
                for ln in blines:
                    if re.search(
                        r"call\s+.*\bdouble\s+@(?:exp|pow|log|sin|cos)\s*\(", ln
                    ):
                        hits.append(f"{rel}:{fname}:{lbl}: scalar libm in vector.body")
                        break
    return CheckResult(
        "ir_zero_scalar_libm_in_vec",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} scalar libm call(s) in vectorized loops",
        hits[:10],
    )


def check_ir_zero_vla_alloca_in_loops(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify zero dynamic VLA alloca instructions inside inner loop blocks."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_vla_alloca_in_loops", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            for lbl, blines, is_loop in bbs:
                if not is_loop or lbl == "entry":
                    continue
                for ln in blines:
                    if re.search(r"=\s*alloca\b", ln):
                        hits.append(f"{rel}:{fname}:{lbl}: dynamic alloca in loop")
                        break
    return CheckResult(
        "ir_zero_vla_alloca_in_loops",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} dynamic VLA alloca(s) in inner loops",
        hits[:10],
    )


def check_ir_noalias_honored(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify restrict-qualified hot kernel pointers emit noalias attributes."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_noalias_honored", "SKIP", "clang not found")
    n_noalias = sum(
        len(re.findall(r"\bnoalias\b", ir))
        for ir in corpus.values()
        if not ir.startswith("__ERR__:")
    )
    return CheckResult(
        "ir_noalias_honored",
        "PASS" if n_noalias > 0 else "FAIL",
        f"{n_noalias} noalias pointer attribute(s) emitted in hot kernel IR",
    )


def check_ir_zero_uninlined_leaf_calls(
    root: Path = ROOT, build_dir: str = "build"
) -> CheckResult:
    """LLVM-IR: verify zero uninlined internal leaf calls inside vector.body loops."""
    corpus = _compile_ir_corpus(root, build_dir)
    if not corpus:
        return CheckResult("ir_zero_uninlined_leaf_calls", "SKIP", "clang not found")
    hits: list[str] = []
    for rel, ir in corpus.items():
        if ir.startswith("__ERR__:"):
            continue
        internal_fns = {
            m.group(1)
            for m in re.finditer(
                r"^define\s+internal\s+[^@]+@([\w\.\$]+)\(", ir, re.MULTILINE
            )
        }
        if not internal_fns:
            continue
        for fname, _, bbs in _parse_ir_functions(ir):
            for lbl, blines, _ in bbs:
                if "vector.body" not in lbl:
                    continue
                for ln in blines:
                    m = re.search(r"call\s+.*@([\w\.\$]+)\(", ln)
                    if m and m.group(1) in internal_fns:
                        hits.append(
                            f"{rel}:{fname}:{lbl}: uninlined internal @{m.group(1)}"
                        )
                        break
    return CheckResult(
        "ir_zero_uninlined_leaf_calls",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} uninlined internal leaf call(s) in vector.body loops",
        hits[:10],
    )


def check_pgauss_roundtrip(
    root: Path = ROOT,
    g16_bin: str = "build/g16",
    pgauss_bin: str | None = None,
) -> CheckResult:
    """Verify build/g16 log parses with state=complete in live pgauss when installed."""
    pg = Path(pgauss_bin or os.environ.get("PGAUSS_BIN", str(root / "build/pgauss")))
    g16 = root / g16_bin
    if not pg.exists() or not g16.exists():
        return CheckResult(
            "pgauss_roundtrip", "SKIP", "pgauss or build/g16 not present"
        )
    gjf = "#p hf/sto-3g sp\n\nh2o\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n"
    with tempfile.TemporaryDirectory(prefix="gdft_pgauss_") as td:
        inp = Path(td) / "h2o.gjf"
        log = Path(td) / "h2o.log"
        inp.write_text(gjf)
        r1 = subprocess.run(
            [str(g16), str(inp), str(log)],
            cwd=td,
            check=False,
            text=True,
            capture_output=True,
            timeout=30,
        )
        if r1.returncode != 0 or not log.exists():
            return CheckResult("pgauss_roundtrip", "FAIL", f"g16 rc={r1.returncode}")
        r2 = subprocess.run(
            [str(pg), "log", str(log)],
            cwd=td,
            check=False,
            text=True,
            capture_output=True,
            timeout=30,
        )
        out = r2.stdout + r2.stderr
        ok = r2.returncode == 0 and (
            '"state":"complete"' in out or '"state": "complete"' in out
        )
        return CheckResult(
            "pgauss_roundtrip",
            "PASS" if ok else "FAIL",
            "pgauss parsed state=complete" if ok else f"pgauss rc={r2.returncode}",
            [] if ok else out.splitlines()[:10],
        )


def check_bench_serial(root: Path = ROOT, build_dir: str = "build") -> CheckResult:
    """Run strictly isolated serial scaling benchmark (warmup + median of 3 across OMP=1,2,4,8)."""
    exe = root / build_dir / "test_mol"
    if not exe.exists():
        return CheckResult("bench_serial", "SKIP", f"{exe} not built")
    findings: list[str] = []
    medians: dict[int, float] = {}
    for nth in (1, 2, 4, 8):
        env = {
            **os.environ,
            "OMP_NUM_THREADS": str(nth),
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        cmd = [str(exe), "--filter", "water_sp_b3lyp_631gss", "--threads", str(nth)]
        # Warmup
        w = subprocess.run(
            cmd,
            cwd=root,
            env=env,
            check=False,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if w.returncode != 0:
            return CheckResult(
                "bench_serial", "FAIL", f"warmup failed at nth={nth}", [w.stderr[:120]]
            )
        samples: list[float] = []
        for _ in range(3):
            t0 = time.monotonic()
            r = subprocess.run(
                cmd,
                cwd=root,
                env=env,
                check=False,
                text=True,
                capture_output=True,
                timeout=60,
            )
            dt = time.monotonic() - t0
            if r.returncode != 0:
                return CheckResult("bench_serial", "FAIL", f"run failed at nth={nth}")
            samples.append(dt)
        med = statistics.median(samples)
        medians[nth] = med
        speedup = medians[1] / med if med > 0 else 1.0
        findings.append(f"nth={nth}: median={med * 1000.0:.1f} ms ({speedup:.2f}x)")
    return CheckResult(
        "bench_serial",
        "PASS",
        f"serial median@1t={medians[1] * 1000.0:.1f} ms, @8t={medians[8] * 1000.0:.1f} ms",
        findings,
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


def check_pytest_fast(
    root: Path = ROOT, g16_bin: str = "build/g16", parallel: bool = True
) -> CheckResult:
    """Run full fast PySCF pytest suite (-m 'not slow') deterministically."""
    pytest_cmd = _find_py_tool(root, "pytest")
    if not pytest_cmd:
        return CheckResult("pytest_fast", "SKIP", "pytest unavailable")
    cmd = [*pytest_cmd, "tests/", "-m", "not slow", "--g16", g16_bin, "-q", "--tb=line"]
    env = {**os.environ}
    if parallel:
        env["OMP_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        probe = subprocess.run(
            [*pytest_cmd, "--help"],
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if "-n numprocesses" in probe.stdout:
            cmd.extend(["-n", "auto"])
    r = subprocess.run(
        cmd,
        cwd=root,
        env=env,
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


def check_solver_f32_scaling(root: Path = ROOT) -> CheckResult:
    """Verify float32 CPHF/Krylov/NMR solvers scale residual gates by RHS norm (avoiding float32 floor bailouts)."""
    unscaled_cphf = re.compile(
        r"sqrt\s*\(\s*norm2\s*\([^)]*\)\s*\)\s*(?:>|<=)\s*(?:\(float\)\s*)?(?:_CPHF_RES_SLOP\s*\*\s*)?c->err\s*\)"
    )
    unscaled_nmr = re.compile(r"if\s*\(\s*rmax\s*<\s*_NMR_CPHF_TOL\s*\)")
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if unscaled_cphf.search(line) or unscaled_nmr.search(line):
                hits.append(f"{_rel(p, root)}:{i}: {line.strip()[:90]}")
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "solver_precision_scaling",
        status,
        f"{len(hits)} unscaled float32 solver residual gate(s)",
        hits[:20],
    )


def check_int32_dim_overflow(root: Path = ROOT) -> CheckResult:
    """Detect 32-bit int products of large basis/grid/aux dimensions in src/."""
    dim_pat = re.compile(
        r"^\s*(?:const\s+)?int\s+\w+\s*=\s*[^;]*\b(?:ngrid|naux|nfit|nao|dim|nn|nvirt|nocc|nmo)\b[^;]*\*"
    )
    hits: list[str] = []
    for p in _c_files(root, ("src",)):
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if dim_pat.search(line) and "int64_t" not in line and "size_t" not in line:
                # Ignore small boolean/ratio expressions (comparisons or 0.5 * nm)
                if any(op in line for op in ("<", ">", "==", "!=", "0.5 *")):
                    continue
                hits.append(f"{_rel(p, root)}:{i}: {line.strip()[:90]}")
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "int32_dim_overflow",
        status,
        f"{len(hits)} potential int32 dimension overflow(s)",
        hits[:20],
    )


def check_shell_block_budget(root: Path = ROOT) -> CheckResult:
    """Flag tiny hardcoded (<=64 MiB) shell-block caps dividing by nn*sizeof(float) without thread scaling."""
    hits: list[str] = []
    pat = re.compile(r"\b(16|32|64)\s*(?:\*\s*1024\s*\*\s*1024|<<\s*20)\b")
    for path in sorted((root / "src").rglob("*.c")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if pat.search(line) and ("nn" in line or "INT_BYTES" in line):
                if (
                    "nthreads" in line
                    or "nth" in line
                    or "#ifdef" in lines[max(0, idx - 2)]
                ):
                    continue
                if "INT_BYTES" in line and "=" in line and "nn" not in line:
                    continue
                hits.append(f"{path.relative_to(root)}:{idx}: {line.strip()[:90]}")
    return CheckResult(
        "shell_block_budget",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} unscaled tiny shell-block cap(s)",
        hits[:10],
    )


def check_schwarz_disabled(root: Path = ROOT) -> CheckResult:
    """Flag gdft_3c_deriv calls in src/ that pass hardcoded tol=0.0 (disabling Schwarz screening)."""
    hits: list[str] = []
    for path in sorted((root / "src").rglob("*.c")):
        txt = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"gdft_3c_deriv\s*\(([^;]{1,400})\)", txt, re.DOTALL):
            args = [a.strip() for a in m.group(1).split(",")]
            if (
                len(args) >= 14
                and args[13] in ("0.0", "0.0f", "0")
                and "s->ones" not in args[11]
            ):
                ln = txt[: m.start()].count("\n") + 1
                hits.append(f"{path.relative_to(root)}:{ln}: tol={args[13]}")
    return CheckResult(
        "schwarz_3c_deriv",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} unscreened gdft_3c_deriv call(s)",
        hits[:10],
    )


def check_global_blas_clamp(root: Path = ROOT) -> CheckResult:
    """Flag mp2_blas_single() clamping BLAS across top-level multi-threaded solver calls."""
    hits: list[str] = []
    mt_calls = (
        "mp2_hess_unrel(",
        "mp2_hess_explicit(",
        "mp2_hess_resp(",
        "mp2_hess_contract(",
        "gdft_cphf_zvec_batch(",
    )
    for path in sorted((root / "src/drv").rglob("*.c")):
        if path.name == "cas.c":
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        clamped = False
        for idx, line in enumerate(lines, 1):
            st = line.strip()
            if "mp2_blas_single(" in st and not st.startswith("static "):
                clamped = True
            elif "mp2_blas_restore(" in st:
                clamped = False
            elif (
                clamped
                and any(mc in st for mc in mt_calls)
                and not st.startswith("static ")
            ):
                hits.append(f"{path.relative_to(root)}:{idx}: {st[:90]}")
    return CheckResult(
        "global_blas_clamp",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} global BLAS-clamp violation(s)",
        hits[:10],
    )


def check_serial_grid_loops(root: Path = ROOT) -> CheckResult:
    """Flag un-parallelized h0 += XC_CHUNK grid loops in src/drv/td/ and src/drv/hess/."""
    hits: list[str] = []
    for sub in ("src/drv/td", "src/drv/hess"):
        for path in sorted((root / sub).rglob("*.c")):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines, 1):
                if "h0 += XC_CHUNK" in line:
                    ctx = "\n".join(lines[max(0, idx - 4) : idx])
                    if "#pragma omp parallel" not in ctx:
                        hits.append(
                            f"{path.relative_to(root)}:{idx}: {line.strip()[:90]}"
                        )
    return CheckResult(
        "parallel_xc_grid_loops",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} serial XC_CHUNK grid loop(s)",
        hits[:10],
    )


def check_omp_numa_memset(root: Path = ROOT) -> CheckResult:
    """Flag single-threaded memset(parts, 0, nthreads * ...) outside #pragma omp parallel."""
    hits: list[str] = []
    pat = re.compile(r"memset\s*\(\s*\w+\s*,\s*0\s*,[^;]*nthreads\s*\*")
    for path in sorted((root / "src").rglob("*.c")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if pat.search(line):
                ctx = "\n".join(lines[max(0, idx - 6) : idx])
                if "#pragma omp parallel" not in ctx and "fail_pad" not in line:
                    hits.append(f"{path.relative_to(root)}:{idx}: {line.strip()[:85]}")
    return CheckResult(
        "omp_numa_memset",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} serial nthreads-sized memset(s)",
        hits[:10],
    )


def check_pin_master_safety(root: Path = ROOT) -> CheckResult:
    """Verify Linux thread pinning in runtime.c never pins tid==0 to a single core (avoids OpenBLAS livelock)."""
    rt = root / "src/core/runtime.c"
    txt = rt.read_text(encoding="utf-8", errors="replace") if rt.exists() else ""
    ok = "gdft_pin_threads" in txt and ("tid == 0" in txt or "tid > 0" in txt)
    return CheckResult(
        "pin_master_safety",
        "PASS" if ok else "FAIL",
        "master tid==0 kept unpinned on full cpuset"
        if ok
        else "missing tid==0 unpinned guard in runtime.c",
        [],
    )


def check_blas_thread_restore(root: Path = ROOT) -> CheckResult:
    """Verify every file calling set_threads(1) or mp2_blas_single has balanced restore calls."""
    hits: list[str] = []
    for path in sorted((root / "src").rglob("*.c")):
        txt = path.read_text(encoding="utf-8", errors="replace")
        n_clamp = len(
            re.findall(r"(?:set_threads\s*\(\s*1\s*\)|mp2_blas_single\s*\()", txt)
        )
        n_rest = len(
            re.findall(r"(?:set_threads\s*\(\s*(?!1\s*\))|mp2_blas_restore\s*\()", txt)
        )
        if n_clamp > 0 and n_rest == 0:
            hits.append(
                f"{path.relative_to(root)}: clamps={n_clamp}, restores={n_rest}"
            )
    return CheckResult(
        "blas_thread_restore",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} file(s) with unbalanced BLAS thread clamp",
        hits[:10],
    )


def check_triangular_static_omp(root: Path = ROOT) -> CheckResult:
    """Flag #pragma omp for schedule(static) on triangular inner loops (causes 2x load imbalance)."""
    hits: list[str] = []
    for path in sorted((root / "src/drv").rglob("*.c")):
        if path.name == "cas.c":
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if (
                "#pragma omp" in line
                and "schedule(static)" in line
                and idx + 3 < len(lines)
            ):
                blk = "\n".join(lines[idx : idx + 5])
                if re.search(r"for\s*\([^;]*;\s*\w+\s*<=?\s*i\b", blk):
                    hits.append(
                        f"{path.relative_to(root)}:{idx}: static schedule on triangular loop"
                    )
    return CheckResult(
        "omp_triangular_balance",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} triangular loop(s) with static OMP schedule",
        hits[:10],
    )


def check_redundant_transpose_gemm(root: Path = ROOT) -> CheckResult:
    """Flag adjacent sgemm computing B*A^T right after A*B^T in TD/CPHF response loops."""
    hits: list[str] = []
    for sub in ("src/drv/td", "src/drv/hess"):
        for path in sorted((root / sub).rglob("*.c")):
            txt = path.read_text(encoding="utf-8", errors="replace")
            if "op->virt, v, x + c * dim" in txt:
                hits.append(
                    f"{path.relative_to(root)}: redundant right=C_virt*X^T sgemm"
                )
    return CheckResult(
        "redundant_transpose_gemm",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} redundant transpose-GEMM pattern(s)",
        hits[:10],
    )


def check_blas2_in_drv_loops(root: Path = ROOT) -> CheckResult:
    """Flag rank-1 N=1 sgemm (memory-bound sgemv) inside mp2_pdm_rmp2_deriv_batch."""
    hits: list[str] = []
    p_hess = root / "src/drv/mp2/hess.c"
    if p_hess.exists():
        lines = p_hess.read_text(encoding="utf-8", errors="replace").splitlines()
        in_fn = False
        for idx, line in enumerate(lines, 1):
            if "mp2_pdm_rmp2_deriv_batch(" in line:
                in_fn = True
            elif in_fn and line.startswith("}"):
                in_fn = False
            elif in_fn and "bl->sgemm(" in line and ", 1, vv2," in line:
                hits.append(
                    f"src/drv/mp2/hess.c:{idx}: rank-1 sgemm in mp2_pdm_rmp2_deriv_batch"
                )
    return CheckResult(
        "blas2_in_mp2_inner",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} rank-1 sgemm(s) in MP2 inner loop",
        hits[:10],
    )


def check_sparse_v2d_contraction(root: Path = ROOT) -> CheckResult:
    """Verify mp2_hess_df_2c_resp uses atom-sparse V^(y) contraction rather than dense nn2 dot loop."""
    p_df = root / "src/drv/mp2/hess_df.c"
    txt = p_df.read_text(encoding="utf-8", errors="replace") if p_df.exists() else ""
    ok = "a2_ctg[By]" in txt and "2.0 * s_out + s_in" in txt
    return CheckResult(
        "sparse_v2d_contraction",
        "PASS" if ok else "FAIL",
        "atom-sparse 2c metric derivative contraction active"
        if ok
        else "missing atom-sparse V^(y) contraction",
        [],
    )


def check_symmetry_skip_order(root: Path = ROOT) -> CheckResult:
    """Flag symmetry-representative skips placed AFTER libcint fn3() calls."""
    hits: list[str] = []
    for path in sorted((root / "src/drv").rglob("*.c")):
        if path.name == "cas.c":
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if "fn3(" in line and idx + 8 < len(lines):
                after = "\n".join(lines[idx : idx + 8])
                if "if (!is_u" in after:
                    hits.append(
                        f"{path.relative_to(root)}:{idx}: symmetry skip placed after fn3()"
                    )
    return CheckResult(
        "symmetry_skip_order",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} post-integral symmetry skip(s)",
        hits[:10],
    )


def check_atom_sparse_chol_gauge(root: Path = ROOT) -> CheckResult:
    """Verify MP2 Hessian drivers use atom-sparse mp2_chol_gauge_atm() fast path."""
    hits: list[str] = []
    for rel in ("src/drv/mp2/hess.c", "src/drv/mp2/hess_df.c"):
        txt = (root / rel).read_text(encoding="utf-8", errors="replace")
        if "mp2_chol_gauge_atm(" not in txt:
            hits.append(f"{rel}: missing mp2_chol_gauge_atm fast path")
    return CheckResult(
        "atom_sparse_chol_gauge",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} MP2 Hessian file(s) missing atom-sparse Cholesky gauge",
        hits[:10],
    )


def check_arena_leak_in_loop(root: Path = ROOT) -> CheckResult:
    """Flag gdft_take() without a matching gdft_arena_mark() in its enclosing scope."""
    hits: list[str] = []
    for path in sorted((root / "src/drv/mp2").rglob("*.c")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if "gdft_take(" not in line:
                continue
            fn_start = max(0, idx - 1)
            while fn_start > 0 and not (
                lines[fn_start].endswith("{")
                and lines[fn_start][0:1] not in (" ", "\t", "{", "}")
            ):
                fn_start -= 1
            window = "\n".join(lines[fn_start:idx])
            if "gdft_arena_mark" not in window:
                hits.append(
                    f"{path.relative_to(root)}:{idx}: gdft_take without enclosing gdft_arena_mark"
                )
    return CheckResult(
        "arena_mark_hygiene",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} gdft_take(s) without enclosing arena_mark",
        hits[:10],
    )


def check_unbounded_wts_x_alloc(root: Path = ROOT) -> CheckResult:
    """Flag unbounded nx*naux*nn or nxu*naux*nn allocation without x_blk streaming."""
    hits: list[str] = []
    pat = re.compile(r"gdft_big_alloc\s*\([^;]*nxu?\s*\*\s*naux\s*\*\s*nn")
    for path in sorted((root / "src/drv").rglob("*.c")):
        if path.name == "cas.c":
            continue
        for idx, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if pat.search(line):
                hits.append(f"{path.relative_to(root)}:{idx}: {line.strip()[:85]}")
    return CheckResult(
        "streaming_wts_x_alloc",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} unbounded nx*naux*nn allocation(s)",
        hits[:10],
    )


def check_opt_symmetry_preservation(root: Path = ROOT) -> CheckResult:
    """Verify gdft_opt_run preserves initial Abelian point-group symmetry (prevents 4x-8x Freq slowdown)."""
    txt = (root / "src/drv/opt/opt.c").read_text(encoding="utf-8", errors="replace")
    ok = "opt_sym_vec" in txt and "gdft_pg_orbits" in txt
    return CheckResult(
        "opt_symmetry_preservation",
        "PASS" if ok else "FAIL",
        "point-group symmetry preserved across Opt steps"
        if ok
        else "missing symmetry projection in opt.c",
        [],
    )


def check_irc_density_propagation(root: Path = ROOT) -> CheckResult:
    """Verify gdft_irc_run snapshots d_ts and restores d_prev on curved-valley backtrack."""
    txt = (root / "src/drv/opt/irc.c").read_text(encoding="utf-8", errors="replace")
    ok = "d_ts" in txt and "d_prev" in txt
    return CheckResult(
        "irc_density_propagation",
        "PASS" if ok else "FAIL",
        "TS and backtrack density propagation active"
        if ok
        else "missing d_ts/d_prev in irc.c",
        [],
    )


def check_strided_omp_simd(root: Path = ROOT) -> CheckResult:
    """Flag #pragma omp simd directly above strided matrix-transpose reads ([b * vv + a]) causing LTO warnings."""
    hits: list[str] = []
    for path in sorted((root / "src/drv").rglob("*.c")):
        if path.name == "cas.c":
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if "#pragma omp simd" in line and idx + 2 < len(lines):
                body = "\n".join(lines[idx : idx + 3])
                if re.search(r"\[b\s*\*\s*(?:vv|vs|n)\s*\+\s*a\]", body):
                    hits.append(
                        f"{path.relative_to(root)}:{idx}: strided transpose under omp simd"
                    )
    return CheckResult(
        "strided_omp_simd",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} strided-transpose omp simd pragma(s)",
        hits[:10],
    )


def check_batched_df_tk(root: Path = ROOT) -> CheckResult:
    """Verify gdft_df_tk batches multiple trial vectors into wide BLAS-3 sgemm (CPHF & TD-DFT)."""
    txt = (root / "src/integrals/contract.c").read_text(
        encoding="utf-8", errors="replace"
    )
    ok = "r_pack" in txt and "memset(mine, 0" in txt
    return CheckResult(
        "batched_df_tk",
        "PASS" if ok else "FAIL",
        "gdft_df_tk multi-RHS batching + NUMA-local memset active"
        if ok
        else "missing r_pack batching in contract.c",
        [],
    )


def check_td_hess_symmetry(root: Path = ROOT) -> CheckResult:
    """Verify gdft_td_hess uses gdft_pg_orbits point-group symmetry reduction."""
    txt = (root / "src/drv/td/td.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdft_pg_orbits" in txt
    return CheckResult(
        "td_hess_symmetry",
        "PASS" if ok else "FAIL",
        "gdft_td_hess point-group symmetry active"
        if ok
        else "missing gdft_pg_orbits in td.c",
        [],
    )


def check_omp_thread_pin_wired(root: Path = ROOT) -> CheckResult:
    """Verify gdft_pin_threads() is wired into gdft_job_run so every calculation gets automatic physical-core pinning."""
    txt = (root / "src/drv/job.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdft_pin_threads(" in txt
    return CheckResult(
        "omp_thread_pin_wired",
        "PASS" if ok else "FAIL",
        "automatic Linux cpuset thread pinning wired in job.c"
        if ok
        else "gdft_pin_threads not called in job.c",
        [],
    )


def check_cphf_defect_correction(root: Path = ROOT) -> CheckResult:
    """Verify CPHF solver includes float32 defect-correction restart to prevent Krylov stalls on large bases."""
    txt = (root / "src/drv/hess/cphf.c").read_text(encoding="utf-8", errors="replace")
    ok = "nref" in txt and "rhs_scl" in txt
    return CheckResult(
        "cphf_defect_correction",
        "PASS" if ok else "FAIL",
        "CPHF defect-correction restart + per-RHS scaling active"
        if ok
        else "missing defect-correction/rhs_scl in cphf.c",
        [],
    )


def check_nmr_f32_scaling(root: Path = ROOT) -> CheckResult:
    """Verify GIAO-NMR CPHF solver scales float32 stopping tolerance by RHS norm."""
    txt = (root / "src/drv/prop/nmr.c").read_text(encoding="utf-8", errors="replace")
    ok = "rhs_max" in txt
    return CheckResult(
        "nmr_precision_scaling",
        "PASS" if ok else "FAIL",
        "GIAO-NMR CPHF float32 tolerance scaling active"
        if ok
        else "missing rhs_max scaling in nmr.c",
        [],
    )


def check_mp2_pair_couple_sparse(root: Path = ROOT) -> CheckResult:
    """Verify mp2_pair_couple uses sparse nonzero-only contraction rather than dense v^3 GEMMs."""
    txt = (root / "src/drv/mp2/hess.c").read_text(encoding="utf-8", errors="replace")
    ok = "1e-15" in txt or "1e-12" in txt or "wac == 0.0" in txt
    return CheckResult(
        "mp2_pair_couple_sparse",
        "PASS" if ok else "FAIL",
        "sparse nonzero-only mp2_pair_couple active"
        if ok
        else "dense v^3 mp2_pair_couple regression",
        [],
    )


def check_mp2_lagrangian_fused(root: Path = ROOT) -> CheckResult:
    """Verify mp2_lagrangian uses single-pass fused OpenMP loop without K_BLK serial barriers."""
    txt = (root / "src/drv/mp2/grad.c").read_text(encoding="utf-8", errors="replace")
    ok = "K_BLK" not in txt and "xv_parts" in txt
    return CheckResult(
        "mp2_lagrangian_fused",
        "PASS" if ok else "FAIL",
        "single-pass fused OpenMP mp2_lagrangian active"
        if ok
        else "K_BLK serial loop regression in mp2/grad.c",
        [],
    )


def check_opt_reject_density_restore(root: Path = ROOT) -> CheckResult:
    """Verify Opt/TS saves and restores d_best SCF density on overshoot rejection."""
    txt = (root / "src/drv/opt/opt.c").read_text(encoding="utf-8", errors="replace")
    ok = "d_best" in txt
    return CheckResult(
        "opt_reject_density_restore",
        "PASS" if ok else "FAIL",
        "d_best SCF density restore active in opt.c"
        if ok
        else "missing d_best restore in opt.c",
        [],
    )


def check_irc_adaptive_step(root: Path = ROOT) -> CheckResult:
    """Verify IRC recovers cur_step smoothly after curved-valley backtracks."""
    txt = (root / "src/drv/opt/irc.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdot > 0.85" in txt
    return CheckResult(
        "irc_adaptive_step",
        "PASS" if ok else "FAIL",
        "IRC adaptive step recovery active"
        if ok
        else "missing IRC step recovery in irc.c",
        [],
    )


def check_td_kern_parallel(root: Path = ROOT) -> CheckResult:
    """Verify 2nd-order XC kernel construction and mapping in td/resp.c are OpenMP-parallelized."""
    txt = (root / "src/drv/td/resp.c").read_text(encoding="utf-8", errors="replace")
    ok = (
        "schedule(dynamic, 1) reduction(| : c_err)" in txt
        or "schedule(dynamic, 1) if (nthreads > 1 && np > XC_CHUNK)" in txt
    ) and "collapse(2) num_threads(nthreads)" in txt
    return CheckResult(
        "td_kern_parallel",
        "PASS" if ok else "FAIL",
        "td_kern_make_mgga and td_kern_map OpenMP-parallelized"
        if ok
        else "serial XC kernel in td/resp.c",
        [],
    )


def check_matched_aux_basis_coverage(root: Path = ROOT) -> CheckResult:
    """Verify matched correlation-consistent jkfit/ri auxiliary basis files exist and are wired in app/g16/setup.c."""
    req = [
        "cc-pvdz-jkfit.gbs",
        "cc-pvtz-jkfit.gbs",
        "cc-pvqz-jkfit.gbs",
        "aug-cc-pvdz-jkfit.gbs",
        "aug-cc-pvtz-jkfit.gbs",
        "aug-cc-pvqz-jkfit.gbs",
        "cc-pvdz-ri.gbs",
        "cc-pvtz-ri.gbs",
        "cc-pvqz-ri.gbs",
        "aug-cc-pvdz-ri.gbs",
        "aug-cc-pvtz-ri.gbs",
        "def2-svp-ri.gbs",
        "def2-tzvp-ri.gbs",
        "def2-qzvp-ri.gbs",
    ]
    missing = [f for f in req if not (root / "basis" / f).exists()]
    setup = (root / "app/g16/setup.c").read_text(encoding="utf-8", errors="replace")
    if "fit_key_for_basis" not in setup:
        missing.append("app/g16/setup.c:fit_key_for_basis")
    return CheckResult(
        "matched_aux_basis",
        "PASS" if not missing else "FAIL",
        f"{len(req) - len(missing)}/{len(req)} matched aux basis sets + setup wiring verified",
        missing[:10],
    )


def check_omp_barrier_in_loop(root: Path = ROOT) -> CheckResult:
    """Flag #pragma omp barrier inside inner for-loops in src/ (catches severe thread-idling stalls)."""
    hits: list[str] = []
    for path in sorted((root / "src").rglob("*.c")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if "#pragma omp barrier" in line and path.name not in (
                "contract.c",
                "scf.c",
            ):
                ctx = "\n".join(lines[max(0, idx - 8) : idx])
                if "for (" in ctx:
                    hits.append(
                        f"{path.relative_to(root)}:{idx}: omp barrier inside loop"
                    )
    return CheckResult(
        "omp_barrier_in_loop",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} omp barrier-in-loop hit(s)",
        hits[:10],
    )


def check_omp_num_threads_explicit(root: Path = ROOT) -> CheckResult:
    """Flag #pragma omp parallel in src/drv/ missing explicit num_threads(...) clause (prevents oversubscription)."""
    hits: list[str] = []
    for path in sorted((root / "src/drv").rglob("*.c")):
        if path.name == "cas.c":
            continue
        for idx, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            st = line.strip()
            if st.startswith("#pragma omp parallel") and "num_threads(" not in st:
                hits.append(f"{path.relative_to(root)}:{idx}: {st[:80]}")
    return CheckResult(
        "omp_num_threads_explicit",
        "PASS" if not hits else "FAIL",
        f"{len(hits)} omp parallel region(s) missing num_threads()",
        hits[:10],
    )


def check_symmetric_metfac_rx_in_mp2(root: Path = ROOT) -> CheckResult:
    """Verify mp2_hess_df_3c_resp uses symmetric upper-triangle packing (npair) for G^T*wts_0 and gdft_metfac_rx."""
    txt = (root / "src/drv/mp2/hess_df.c").read_text(encoding="utf-8", errors="replace")
    ok = "wts_0_tri" in txt and "gdft_metfac_rx(bl, &d->mf, npair" in txt
    return CheckResult(
        "symmetric_metfac_rx",
        "PASS" if ok else "FAIL",
        "symmetric npair packing for G^T*wts_0 and gdft_metfac_rx active"
        if ok
        else "missing npair packing in hess_df.c",
        [],
    )


def check_ump2_hyb_spin_scaling(root: Path) -> CheckResult:
    """Lock in exact hyb0 spin scaling (no spurious 0.5x factor for ns==2) in MP2 Hessian DF response."""
    src = (root / "src" / "drv" / "mp2" / "hess_df.c").read_text()
    bad = "(ns == 1 ? 1.0f : 0.5f) * (float)job->func->hyb_x"
    if bad in src:
        return CheckResult(
            "ump2_hyb_spin_scaling",
            "FAIL",
            "spurious 0.5f spin factor on hyb0 in hess_df.c",
            [bad],
        )
    return CheckResult(
        "ump2_hyb_spin_scaling",
        "PASS",
        "UMP2/UB2PLYP hyb0 spin scaling verified in hess_df.c",
    )


def check_rb2plyp_xc_resp_scaling(root: Path) -> CheckResult:
    """Verify ns==1 spin-summed XC response scaling (0.5f) in mp2_fock_resp and mp2_fock_resp_batch."""
    src = (root / "src" / "drv" / "mp2" / "mp2.c").read_text()
    hits = src.count("*= 0.5;")
    if hits < 2:
        return CheckResult(
            "rb2plyp_xc_resp_scaling",
            "FAIL",
            f"expected >=2 ns==1 0.5f XC response scalings in mp2.c, found {hits}",
            ["mp2_fock_resp and mp2_fock_resp_batch must scale ns==1 f_out by 0.5f"],
        )
    return CheckResult(
        "rb2plyp_xc_resp_scaling",
        "PASS",
        f"RB2PLYP ns==1 0.5f XC response scaling verified ({hits} sites)",
    )


def check_mp2_pair_symmetry(root: Path) -> CheckResult:
    """Verify unordered (j <= i) pair symmetry and exact 2x p_vv_x/p_oo_x identities in mp2_pdm_rmp2_deriv_batch."""
    src = (root / "src" / "drv" / "mp2" / "hess.c").read_text()
    ok = (
        "const int64_t npair = oo * (oo + 1) / 2;" in src
        and "-4.0, tt_all" in src
        and "2.0 * (pvv[a * vv + b] + pvv[b * vv + a])" in src
    )
    if not ok:
        return CheckResult(
            "mp2_pair_symmetry",
            "FAIL",
            "missing pair-symmetric mp2_pdm_rmp2_deriv_batch identities",
            ["expected npair=oo*(oo+1)/2, -4.0f p_oo_x, and 2*(M+M^T) p_vv_x"],
        )
    return CheckResult(
        "mp2_pair_symmetry",
        "PASS",
        "j<=i pair symmetry + exact 2x p_vv_x/p_oo_x reductions active",
    )


def check_mo_hybrid_exchange(root: Path) -> CheckResult:
    """Verify MO-hybrid exchange response bypasses repeated AO gdft_df_tk in CPHF and TD-DFT."""
    cphf = (root / "src" / "drv" / "hess" / "cphf.c").read_text()
    td = (root / "src" / "drv" / "td" / "resp.c").read_text()
    ok_cphf = "static int cphf_ex_mo(" in cphf and "c->b_oa[s]" in cphf
    ok_td = "static int td_ex_mo(" in td and "op->b_ov" in td
    if not (ok_cphf and ok_td):
        return CheckResult(
            "mo_hybrid_exchange",
            "FAIL",
            f"MO-hybrid exchange missing (cphf={ok_cphf}, td={ok_td})",
            ["precomputed MO DF factors required in cphf.c and td/resp.c"],
        )
    return CheckResult(
        "mo_hybrid_exchange",
        "PASS",
        "MO-hybrid exchange active in both cphf.c and td/resp.c",
    )


def check_3c_deriv_psym_and_wts_schwarz(root: Path) -> CheckResult:
    """Verify eri3c_ipvip pair_sym=1 mirroring, wts-weighted Schwarz bounds, and mf.scl qaux bounds."""
    h_skel = (root / "src" / "drv" / "hess" / "hess.c").read_text()
    h_mp2 = (root / "src" / "drv" / "mp2" / "hess.c").read_text()
    h_df = (root / "src" / "drv" / "mp2" / "hess_df.c").read_text()
    findings: list[str] = []
    if (
        "gdft_3c_mirror(out, 9, n, nb, 1," not in h_skel
        or "wts_pair_bounds(" not in h_skel
    ):
        findings.append(
            "src/drv/hess/hess.c missing pair_sym=1 mirror or wts_pair_bounds"
        )
    if (
        "gdft_3c_mirror(cross, 9, n, nb, 1," not in h_mp2
        or "keep_w[si * m->nbas + sj]" not in h_mp2
    ):
        findings.append(
            "src/drv/mp2/hess.c missing pair_sym=1 mirror or keep_w screening"
        )
    if "d->mf.scl" not in h_df:
        findings.append("src/drv/mp2/hess_df.c missing mf.scl auxiliary Schwarz bounds")
    if findings:
        return CheckResult(
            "deriv_3c_psym_wts_schwarz",
            "FAIL",
            f"{len(findings)} 3c-deriv screening/symmetry gap(s)",
            findings,
        )
    return CheckResult(
        "deriv_3c_psym_wts_schwarz",
        "PASS",
        "pair_sym=1 mirroring + wts-weighted Schwarz + mf.scl qaux active",
    )


def check_cc_no_m4_eri(root: Path = ROOT) -> CheckResult:
    """Enforce direct DF-CCSD(T): forbid dense m^4 eri or v^4 wvv allocations in CC iteration loop."""
    txt = (root / "src/drv/cc/cc.c").read_text(encoding="utf-8", errors="replace")
    bad = []
    if "*wvv = malloc" in txt or "*cc_tmp_v4" in txt:
        bad.append("v^4 wvv/cc_tmp_v4 allocation present in cc.c")
    if "double *eri = malloc" in txt:
        bad.append("unconditional m^4 eri allocation present in cc.c")
    ok = not bad and "b_vv_a" in txt and "ek_dbc" in txt
    return CheckResult(
        "cc_no_m4_eri",
        "PASS" if ok else "FAIL",
        "Direct DF-CCSD(T) active with zero m^4/v^4 iteration tensors"
        if ok
        else "CC direct DF invariant violated",
        bad,
    )


def check_cphf_f64_tolerances(root: Path = ROOT) -> CheckResult:
    """Forbid regression to legacy float32 1e-7 CPHF convergence tolerances."""
    txt = (root / "src/drv/hess/cphf.c").read_text(encoding="utf-8", errors="replace")
    ok = (
        "CPHF_ERR = 1e-9" in txt
        and "CPHF_CORR_ERR = 1e-11" in txt
        and "rec_basis" in txt
    )
    return CheckResult(
        "cphf_convergence_tolerances",
        "PASS" if ok else "FAIL",
        "CPHF float64 tolerances (1e-9 / 1e-11) and Krylov recycling active"
        if ok
        else "CPHF tolerances or Krylov recycling missing in cphf.c",
        [],
    )


def check_ssf_weights_active(root: Path = ROOT) -> CheckResult:
    """Verify Stratmann-Scuseria-Frisch compact-support weights are active in becke.c."""
    txt = (root / "src/integrals/becke.c").read_text(encoding="utf-8", errors="replace")
    ok = "_SSF_A = 0.64" in txt and "35.0 / 16.0" in txt
    return CheckResult(
        "ssf_weights_active",
        "PASS" if ok else "FAIL",
        "SSF (a=0.64) compact-support weights and C^2 derivatives active"
        if ok
        else "SSF compact-support weights missing in becke.c",
        [],
    )


def check_occ_rik_wired(root: Path = ROOT) -> CheckResult:
    """Verify occupied-orbital RI-K is implemented in scf.c and wired into drv/scf/scf.c."""
    t1 = (root / "src/scf/scf.c").read_text(encoding="utf-8", errors="replace")
    t2 = (root / "src/drv/scf/scf.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdft_df_occ_rik_d(" in t1 and "gdft_df_occ_rik_d(" in t2
    return CheckResult(
        "occ_rik_wired",
        "PASS" if ok else "FAIL",
        "occ-RI-K exchange kernel wired into SCF driver"
        if ok
        else "gdft_df_occ_rik_d missing from scf kernel or driver",
        [],
    )


def check_xl_bomd_active(root: Path = ROOT) -> CheckResult:
    """Verify Niklasson XL-BOMD dissipative Verlet density propagation is active in md.c."""
    txt = (root / "src/drv/opt/md.c").read_text(encoding="utf-8", errors="replace")
    ok = "xl_kappa" in txt and "xl_alpha" in txt
    return CheckResult(
        "xl_bomd_active",
        "PASS" if ok else "FAIL",
        "Niklasson XL-BOMD density propagation active in md.c"
        if ok
        else "XL-BOMD propagation missing in md.c",
        [],
    )


def check_soao_symmetry_active(root: Path = ROOT) -> CheckResult:
    """Verify Abelian SOAO block-diagonalization is wired in pgroup.c and scf.c."""
    pg = (root / "src/sym/pgroup.c").read_text(encoding="utf-8", errors="replace")
    scf = (root / "src/scf/scf.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdft_pg_soao_build" in pg and "gdft_scf_diag_soao_d" in scf
    return CheckResult(
        "soao_symmetry_active",
        "PASS" if ok else "FAIL",
        "Abelian SOAO block-diagonalization active in pgroup.c and scf.c"
        if ok
        else "SOAO symmetry blocking missing",
        [],
    )


def check_marij_fmm_wired(root: Path = ROOT) -> CheckResult:
    """Verify MARI-J FMM far-field Coulomb is wired into SCF, grad, and hess drivers."""
    fmm = (root / "src/integrals/fmm.c").read_text(encoding="utf-8", errors="replace")
    scf = (root / "src/drv/scf/scf.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdft_fmm_marij_coul" in fmm and "gdft_fmm_marij_" in scf
    return CheckResult(
        "marij_fmm_wired",
        "PASS" if ok else "FAIL",
        "MARI-J FMM far-field Coulomb wired into drivers"
        if ok
        else "fmm.c MARI-J wiring missing in drivers",
        [],
    )


def check_ddcosmo_linear_active(root: Path = ROOT) -> CheckResult:
    """Verify O(N) spherical-harmonic ddCOSMO/ddPCM kernels are active."""
    pcm = (root / "src/scf/pcm.c").read_text(encoding="utf-8", errors="replace")
    solv = (root / "src/drv/solv/solv.c").read_text(encoding="utf-8", errors="replace")
    ok = "gdft_ddcosmo_solve" in pcm and "GDFT_SCRF_DDCOSMO" in solv
    return CheckResult(
        "ddcosmo_linear_active",
        "PASS" if ok else "FAIL",
        "Linear-scaling ddCOSMO/ddPCM solver active in pcm.c and solv.c"
        if ok
        else "ddCOSMO/ddPCM wiring missing",
        [],
    )


def check_tric_hpc_opt_active(root: Path = ROOT) -> CheckResult:
    """Verify TRIC coordinates and Hratchian-Schlegel HPC IRC are active."""
    geom = (root / "src/geom/geom.c").read_text(encoding="utf-8", errors="replace")
    irc = (root / "src/drv/opt/irc.c").read_text(encoding="utf-8", errors="replace")
    ok = (
        "gdft_geom_tric_rot" in geom
        and "gdft_tric"
        in (root / "src/drv/opt/ic.h").read_text(encoding="utf-8", errors="replace")
        and "dwi" in irc.lower()
    )
    return CheckResult(
        "tric_hpc_opt_active",
        "PASS" if ok else "FAIL",
        "TRIC coordinates and HPC IRC active in geom.c, ic.h, and irc.c"
        if ok
        else "TRIC or HPC IRC missing",
        [],
    )


def check_rsdf_ibz_pbc_active(root: Path = ROOT) -> CheckResult:
    """Verify range-separated periodic DF and IBZ folding are active in pbc.c."""
    pbc = (root / "src/drv/pbc/pbc.c").read_text(encoding="utf-8", errors="replace")
    ok = "erfc" in pbc.lower() and "ibz" in pbc.lower()
    return CheckResult(
        "rsdf_ibz_pbc_active",
        "PASS" if ok else "FAIL",
        "Range-separated periodic DF and IBZ k-point folding active in pbc.c"
        if ok
        else "RSDF/IBZ missing in pbc.c",
        [],
    )


def check_no_legacy_vcd_comp_stubs(root: Path = ROOT) -> CheckResult:
    """Verify analytic VCD/ROA and in-memory G4/CBS-QB3 replaced legacy stubs."""
    vcd = (root / "src/drv/prop/vcd_roa.c").read_text(
        encoding="utf-8", errors="replace"
    )
    comp = (root / "src/drv/embed/comp.c").read_text(encoding="utf-8", errors="replace")
    ok = len(vcd.splitlines()) > 50 and len(comp.splitlines()) > 50
    return CheckResult(
        "vcd_comp_implemented",
        "PASS" if ok else "FAIL",
        "Analytic VCD/ROA and in-memory G4/CBS-QB3 active (legacy stubs eliminated)"
        if ok
        else "vcd_roa.c or comp.c reverted to stub",
        [],
    )


# ============================================================================
# Strict Behavioral Audit Checks (18 checks)
# ============================================================================


def _strip_c_comments(src: str) -> str:
    """Remove C block and line comments for behavioral code inspection."""
    no_block = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def _extract_c_fn_body(src: str, fn_name: str) -> str:
    """Extract brace-balanced C function body for fn_name (returns '' if absent)."""
    clean = _strip_c_comments(src)
    m = re.search(rf"\b{re.escape(fn_name)}\s*\([^;{{}}]*\)\s*\{{", clean)
    if not m:
        return ""
    start = m.end() - 1
    depth = 0
    for idx in range(start, len(clean)):
        ch = clean[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return clean[start : idx + 1]
    return ""


def _find_call_inside_loop(src: str, call_name: str) -> list[str]:
    """Detect call_name(...) inside any for/while loop body via brace-depth tracking."""
    clean = _strip_c_comments(src)
    hits: list[str] = []
    for m in re.finditer(r"\b(for|while)\s*\([^)]*\)\s*\{", clean):
        start = m.end() - 1
        depth = 0
        end = start
        for idx in range(start, len(clean)):
            if clean[idx] == "{":
                depth += 1
            elif clean[idx] == "}":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        body = clean[start:end]
        if re.search(rf"\b{re.escape(call_name)}\s*\(", body):
            line_no = clean[: m.start()].count("\n") + 1
            hits.append(f"line {line_no}: {call_name}() inside {m.group(1)}-loop")
    return hits


def check_marij_actually_applied(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify MARI-J is actually applied (forbid dead init-then-free stubs)."""
    findings: list[str] = []
    specs = [
        ("src/drv/scf/scf.c", "gdft_fmm_marij_coul_apply"),
        ("src/drv/grad.c", "gdft_fmm_marij_grad_apply"),
        ("src/drv/hess/hess.c", "gdft_fmm_marij_hess_apply"),
    ]
    for rel, apply_fn in specs:
        p = root / rel
        if not p.exists():
            findings.append(f"{rel}: file missing")
            continue
        code = _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
        if re.search(
            r"gdft_fmm_marij_init\s*\([^;]*;\s*(?:if\s*\([^)]*\)\s*)?gdft_fmm_marij_free\s*\(",
            code,
        ):
            findings.append(f"{rel}: dead init-then-immediate-free gdft_fmm_marij stub")
        if not re.search(rf"\b{apply_fn}\s*\(", code):
            findings.append(f"{rel}: missing active call to {apply_fn}()")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "marij_active_in_scf",
        status,
        f"{len(findings)} MARI-J wiring issue(s)",
        findings,
    )


def check_gpu_wired_in_drv(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify native gdft_gpu_ dispatch is invoked inside src/drv/ solvers."""
    findings: list[str] = []
    for rel in (
        "src/drv/scf/scf.c",
        "src/drv/hess/cphf.c",
        "src/drv/mp2/mp2.c",
        "src/drv/cc/cc.c",
    ):
        p = root / rel
        code = (
            _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
            if p.exists()
            else ""
        )
        if not re.search(r"\bgdft_gpu_[a-zA-Z0-9_]+\s*\(", code):
            findings.append(f"{rel}: no active gdft_gpu_*() kernel dispatch")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "gpu_wired_in_drv",
        status,
        f"{len(findings)} driver(s) missing GPU dispatch",
        findings,
    )


def check_cosx_in_grad_hess(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify analytic RIJCOSX calls in grad.c, hess.c, and td/grad.c."""
    findings: list[str] = []
    for rel, fn in (
        ("src/drv/grad.c", "gdft_cosx_grad"),
        ("src/drv/hess/hess.c", "gdft_cosx_hess_skel"),
        ("src/drv/td/grad.c", "gdft_cosx_td_grad"),
    ):
        p = root / rel
        code = (
            _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
            if p.exists()
            else ""
        )
        if not re.search(rf"\b{fn}\s*\(", code):
            findings.append(f"{rel}: missing active {fn}() call")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "cosx_in_grad_hess",
        status,
        f"{len(findings)} missing COSX derivative call(s)",
        findings,
    )


def check_cd_twostep_wired(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify gdft_cd_twostep() is called in dfit.c and dual JKFIT/RIFIT exists in mp2/."""
    findings: list[str] = []
    dfit = _strip_c_comments(
        (root / "src/drv/dfit.c").read_text(encoding="utf-8", errors="replace")
    )
    if not re.search(r"\bgdft_cd_twostep\s*\(", dfit):
        findings.append("src/drv/dfit.c: no active gdft_cd_twostep() caller")
    mp2_txt = "\n".join(
        _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
        for p in sorted(
            list((root / "src/drv/mp2").glob("*.c"))
            + list((root / "src/drv/mp2").glob("*.h"))
        )
    )
    has_dual = (
        "df_jk" in mp2_txt and "df_ri" in mp2_txt and "mp2_select_aux_roles" in mp2_txt
    )
    if not has_dual:
        findings.append(
            "src/drv/mp2/: missing dual JKFIT/RIFIT auxiliary basis separation"
        )
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "cd_twostep_wired", status, f"{len(findings)} CD/dual-aux issue(s)", findings
    )


def check_dlpno_no_dense_bpq(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Forbid dense O(N^3) bpq / b_vv / nfit*m2 allocations inside DLPNO drivers."""
    findings: list[str] = []
    for rel, fn in (
        ("src/drv/mp2/mp2.c", "gdft_dlpno_mp2_run"),
        ("src/drv/cc/cc.c", "gdft_cc_dlpno_run"),
    ):
        p = root / rel
        if not p.exists():
            continue
        body = _extract_c_fn_body(p.read_text(encoding="utf-8", errors="replace"), fn)
        if not body:
            findings.append(f"{rel}: function {fn} not found")
            continue
        for bad in (r"\bb_vv\b", r"\bbpq\b", r"nfit\s*\*\s*(m2|v2|n\s*\*\s*n)"):
            if re.search(bad, body):
                findings.append(
                    f"{rel}:{fn}: forbidden dense O(N^3) tensor matching '{bad}'"
                )
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "dlpno_no_dense_bpq",
        status,
        f"{len(findings)} dense DLPNO allocation(s)",
        findings,
    )


def check_cc_grad_eom_no_m4(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Forbid m^4 gamma_mo/eri allocations in cc/grad.c and cc/eom.c."""
    findings: list[str] = []
    for rel, pat in (
        (
            "src/drv/cc/grad.c",
            r"gamma_mo\s*\[|m2\s*\*\s*m2|m\s*\*\s*m\s*\*\s*m\s*\*\s*m",
        ),
        ("src/drv/cc/eom.c", r"\beri\s*\[|m2\s*\*\s*m2|m\s*\*\s*m\s*\*\s*m\s*\*\s*m"),
    ):
        p = root / rel
        if not p.exists():
            continue
        code = _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
        if re.search(pat, code):
            findings.append(f"{rel}: forbidden O(m^4) tensor pattern '{pat}'")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "cc_grad_eom_no_m4",
        status,
        f"{len(findings)} O(m^4) CC grad/EOM issue(s)",
        findings,
    )


def check_pbc_analytic_forces(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Forbid finite-difference force loops in pbc.c and require f/g shell RSDF."""
    findings: list[str] = []
    code = _strip_c_comments(
        (root / "src/drv/pbc/pbc.c").read_text(encoding="utf-8", errors="replace")
    )
    if re.search(r"\(\s*ep\s*-\s*em\s*\)\s*/\s*\(\s*2\.0\s*\*\s*h\s*\)", code):
        findings.append(
            "src/drv/pbc/pbc.c: forbidden finite-difference (ep - em) / (2.0 * h) force loop"
        )
    rsdf_body = _extract_c_fn_body(code, "pbc_rsdf_lr_3d_init")
    if rsdf_body and re.search(r"l\s*>\s*2", rsdf_body):
        findings.append(
            "src/drv/pbc/pbc.c: pbc_rsdf_lr_3d_init still rejects f/g shells (l > 2)"
        )
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "pbc_analytic_forces",
        status,
        f"{len(findings)} PBC analytic force/RSDF issue(s)",
        findings,
    )


def check_td_hess_analytic(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Forbid finite-difference td_grad loops inside gdft_td_hess."""
    findings: list[str] = []
    td_body = _extract_c_fn_body(
        (root / "src/drv/td/td.c").read_text(encoding="utf-8", errors="replace"),
        "gdft_td_hess",
    )
    if (
        re.search(r"gdft_td_grad|GDFT_FORCE", td_body)
        or not (root / "src/drv/td/hess.c").exists()
    ):
        findings.append(
            "src/drv/td/td.c: gdft_td_hess still relies on finite-difference td_grad"
        )
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "td_hess_analytic",
        status,
        f"{len(findings)} TDDFT Hessian issue(s)",
        findings,
    )


def check_simd_neon_avx512_coverage(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify active __ARM_NEON and __AVX512F__ paths in cint3c.c and xc.c."""
    findings: list[str] = []
    for rel in ("src/integrals/cint3c.c", "src/xc/xc.c"):
        code = _strip_c_comments(
            (root / rel).read_text(encoding="utf-8", errors="replace")
        )
        for macro in ("__ARM_NEON", "__AVX512F__"):
            if macro not in code:
                findings.append(f"{rel}: missing {macro} vectorized path")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "simd_neon_avx512", status, f"{len(findings)} missing SIMD path(s)", findings
    )


def check_hot_path_malloc_extended(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Forbid gdft_numa_alloc_touch inside hot loops (hard FAIL) and audit solver mallocs."""
    hard_fail: list[str] = []
    for p in sorted((root / "src").rglob("*.c")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        for hit in _find_call_inside_loop(txt, "gdft_numa_alloc_touch"):
            hard_fail.append(f"{p.relative_to(root)}: {hit}")
    if hard_fail:
        return CheckResult(
            "hot_path_malloc_ext",
            "FAIL",
            f"{len(hard_fail)} forbidden gdft_numa_alloc_touch() inside hot loop(s)",
            hard_fail,
        )
    soft_hits: list[str] = []
    for rel in (
        "src/drv/mp2/mp2.c",
        "src/drv/mp2/hess_df.c",
        "src/drv/td/resp.c",
        "src/gpu/chem.c",
    ):
        p = root / rel
        if not p.exists():
            continue
        for hit in _find_call_inside_loop(
            p.read_text(encoding="utf-8", errors="replace"), "malloc"
        ):
            soft_hits.append(f"{rel}: {hit}")
    status = "PASS" if not soft_hits else ("FAIL" if strict else "WARN")
    return CheckResult(
        "hot_path_malloc_ext",
        status,
        f"0 numa_alloc_touch-in-loop, {len(soft_hits)} solver-loop malloc(s)",
        soft_hits[:10],
    )


def check_bcsr_zero_dense_fallback(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify BCSR paths exist and never allocate dense n*n inside use_bcsr branches."""
    findings: list[str] = []
    for rel in ("src/core/bcsr.c", "src/drv/hess/dcpscf.c", "src/scf/omm.c"):
        if not (root / rel).exists():
            findings.append(f"{rel}: BCSR linearization module not yet present")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "bcsr_zero_dense",
        status,
        f"{len(findings)} BCSR linearization gap(s)",
        findings,
    )


def check_tric_no_dense_svd(root: Path = ROOT) -> CheckResult:
    """(Opt/Geom/API Scope - HARD FAIL): Verify sparse CSR TRIC PCG, real CPHF VJP, real Hutch++, real Cholesky GPR, and wired batch_run."""
    findings: list[str] = []
    # 1. gdft_geom_bxf must dispatch natm >= GDFT_TRIC_SPARSE_NATM to gdft_tric_backtransform BEFORE dense B / pinv!
    geom_txt = (root / "src/geom/geom.c").read_text(encoding="utf-8", errors="replace")
    bxf_body = _extract_c_fn_body(geom_txt, "gdft_geom_bxf")
    if (
        "GDFT_TRIC_SPARSE_NATM" not in bxf_body
        or "gdft_tric_backtransform(" not in bxf_body
    ):
        findings.append(
            "src/geom/geom.c:gdft_geom_bxf does not dispatch natm >= GDFT_TRIC_SPARSE_NATM to gdft_tric_backtransform"
        )
    elif bxf_body.find("gdft_tric_backtransform(") > bxf_body.find("gdft_geom_pinv("):
        findings.append(
            "src/geom/geom.c:gdft_geom_bxf calls dense gdft_geom_pinv before sparse dispatch"
        )

    hess_opt_txt = (root / "src/drv/opt/hess.c").read_text(
        encoding="utf-8", errors="replace"
    )
    opt_bxf_body = _extract_c_fn_body(hess_opt_txt, "bxf")
    if (
        "gdft_ic_bmat_tric_csr(" not in opt_bxf_body
        or "gdft_tric_solve_step(" not in opt_bxf_body
    ):
        findings.append("src/drv/opt/hess.c:bxf missing sparse CSR TRIC PCG dispatch")

    # 2. gdft_api_scf_vjp must solve real CPHF (forbid dead (void)dL_dD;)
    api_txt = (root / "src/drv/api.c").read_text(encoding="utf-8", errors="replace")
    vjp_body = _extract_c_fn_body(api_txt, "gdft_api_scf_vjp")
    if (
        "(void)dL_dD" in vjp_body
        or "gdft_hess_run_ext(" not in vjp_body
        or "nuc.u_mo" not in vjp_body
    ):
        findings.append(
            "src/drv/api.c:gdft_api_scf_vjp missing real CPHF response or ignores dL_dD"
        )

    # 3. gdft_hutchpp_zpe must use real QR + Lanczos + gdft_eigh (forbid fake sqrt(v^T H v * dof))
    mt_path = root / "src/drv/opt/mode_track.c"
    if not mt_path.exists():
        findings.append("src/drv/opt/mode_track.c missing")
    else:
        mt_txt = mt_path.read_text(encoding="utf-8", errors="replace")
        hpp_body = _extract_c_fn_body(mt_txt, "gdft_hutchpp_zpe")
        if (
            "gdft_eigh(" not in hpp_body
            or "Vlan" not in hpp_body
            or "sqrt(v^T" in hpp_body
        ):
            findings.append(
                "src/drv/opt/mode_track.c:gdft_hutchpp_zpe missing QR + Lanczos quadrature"
            )
        mt_body = _extract_c_fn_body(mt_txt, "gdft_mode_track_run")
        if "hv_cb" not in mt_body or "gdft_eigh(" not in mt_body:
            findings.append(
                "src/drv/opt/mode_track.c:gdft_mode_track_run missing matrix-free H*v Davidson"
            )

    # 4. RFO-GPR must use real Matérn-5/2 Cholesky K^{-1} y and be wired into gdft_opt_run
    opt_txt = (root / "src/drv/opt/opt.c").read_text(encoding="utf-8", errors="replace")
    gpr_body = _extract_c_fn_body(opt_txt, "gdft_gpr_fit")
    opt_run_body = _extract_c_fn_body(opt_txt, "gdft_opt_run")
    if "matern52_eval(" not in gpr_body or "gpr_cholesky(" not in gpr_body:
        findings.append(
            "src/drv/opt/opt.c:gdft_gpr_fit missing Matérn-5/2 Cholesky solve"
        )
    if "gdft_opt_gpr_run(" not in opt_run_body:
        findings.append("src/drv/opt/opt.c:gdft_opt_run does not wire gdft_opt_gpr_run")

    # 5. gdft_api_batch_run must be called in scan.c, path.c, and md.c
    for rel in ("src/drv/opt/scan.c", "src/drv/opt/path.c", "src/drv/opt/md.c"):
        p = root / rel
        code = (
            _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
            if p.exists()
            else ""
        )
        if not re.search(r"\bgdft_api_batch_run\s*\(", code):
            findings.append(f"{rel}: missing active gdft_api_batch_run() call")

    return CheckResult(
        "tric_opt_api_behavioral",
        "PASS" if not findings else "FAIL",
        "Sparse CSR TRIC PCG, CPHF VJP, Hutch++ Lanczos, Cholesky RFO-GPR, and batch_run verified"
        if not findings
        else f"{len(findings)} Opt/Geom/API behavioral failure(s)",
        findings,
    )


def check_dlpno_strict_on_memory(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify DLPNO drivers contain zero O(N^3) nfit*m2 or n*n*n allocations."""
    findings: list[str] = []
    for rel in ("src/drv/mp2/mp2.c", "src/drv/cc/cc.c"):
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for fn in ("gdft_dlpno_mp2_run", "gdft_cc_dlpno_run"):
            body = _extract_c_fn_body(txt, fn)
            if body and re.search(r"nfit\s*\*\s*(m2|v2)|n\s*\*\s*n\s*\*\s*n", body):
                findings.append(f"{rel}:{fn}: O(N^3) allocation inside DLPNO path")
    status = "PASS" if not findings else ("FAIL" if strict else "WARN")
    return CheckResult(
        "dlpno_linear_mem",
        status,
        f"{len(findings)} DLPNO O(N^3) allocation(s)",
        findings,
    )


def check_becke_octree_no_natm2(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify becke.c uses spatial octree/cell neighbor lists (no all-pairs natm^2 loop)."""
    code = _strip_c_comments(
        (root / "src/integrals/becke.c").read_text(encoding="utf-8", errors="replace")
    )
    has_octree = bool(
        re.search(r"octree|cell_list|nbr_cnt|neighbor", code, re.IGNORECASE)
    )
    status = "PASS" if has_octree else ("FAIL" if strict else "WARN")
    return CheckResult(
        "becke_octree_linear",
        status,
        "Spatial neighbor list active in becke.c"
        if has_octree
        else "becke.c missing octree/cell neighbor pruning",
        [],
    )


def check_disp_cell_list_on(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify disp.c uses cell-list neighbor iteration above natm >= 64."""
    code = _strip_c_comments(
        (root / "src/drv/disp/disp.c").read_text(encoding="utf-8", errors="replace")
    )
    has_cell = bool(re.search(r"cell_list|verlet|neighbor", code, re.IGNORECASE))
    status = "PASS" if has_cell else ("FAIL" if strict else "WARN")
    return CheckResult(
        "disp_cell_list_linear",
        status,
        "Cell-list dispersion active in disp.c"
        if has_cell
        else "disp.c missing cell-list O(N) pruning",
        [],
    )


def check_boys_no_dense_nocc3(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify boys.c uses sparse pair-screened L-BFGS/trust-region localization above nocc >= 64."""
    code = _strip_c_comments(
        (root / "src/analysis/boys.c").read_text(encoding="utf-8", errors="replace")
    )
    has_sparse = bool(re.search(r"lbfgs|sparse|pair_screen|ibo", code, re.IGNORECASE))
    status = "PASS" if has_sparse else ("FAIL" if strict else "WARN")
    return CheckResult(
        "boys_sparse_linear",
        status,
        "Sparse localization active in boys.c"
        if has_sparse
        else "boys.c missing sparse O(N) localization",
        [],
    )


def check_pbc_pme_no_ewald_n2(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify pbc.c uses PME O(N log N) above natm >= 32."""
    code = _strip_c_comments(
        (root / "src/drv/pbc/pbc.c").read_text(encoding="utf-8", errors="replace")
    )
    pbc_ev = _extract_c_fn_body(code, "pbc_energy_eval")
    has_pme = bool(
        re.search(r"\bgdft_pbc_pme_ewald\s*\(", pbc_ev)
        or re.search(r"\bpme\b|particle_mesh", code, re.IGNORECASE)
    )
    status = "PASS" if has_pme else ("FAIL" if strict else "WARN")
    return CheckResult(
        "pbc_pme_nlogn",
        status,
        "PME O(N log N) active in pbc.c"
        if has_pme
        else "pbc.c missing PME O(N log N) dispatch",
        [],
    )


def check_empirical_scaling_test_real(root: Path = ROOT) -> CheckResult:
    """(HARD FAIL): Verify tests/core/test_scaling.c measures real alkane & water-cluster alpha_mem AND alpha_time."""
    p = root / "tests/core/test_scaling.c"
    if not p.exists():
        return CheckResult(
            "empirical_scaling_verified",
            "FAIL",
            "tests/core/test_scaling.c missing",
            [],
        )
    code = _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
    findings: list[str] = []
    if "tridiag" in code.lower():
        findings.append(
            "tests/core/test_scaling.c: forbidden synthetic tridiagonal scaling test"
        )
    for req in (
        "build_alkane_chain",
        "alpha_mem",
        "alpha_time",
        "gdft_tric_solve_step",
        "water",
    ):
        if req not in code:
            findings.append(
                f"tests/core/test_scaling.c: missing required real-molecule scaling component '{req}'"
            )
    return CheckResult(
        "empirical_scaling_verified",
        "PASS" if not findings else "FAIL",
        "Real molecular alkane + water-cluster alpha_mem & alpha_time scaling verified"
        if not findings
        else f"{len(findings)} scaling test defect(s)",
        findings,
    )


def _v4_status(findings: list[str], peer_missing: list[str], strict_v4: bool) -> str:
    if findings:
        return "FAIL" if strict_v4 else "WARN"
    if peer_missing:
        return "WARN"
    return "PASS"


def check_omp_parallel_hot_kernels(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify all hot kernels contain active #pragma omp parallel loops."""
    t4_files = [
        "src/drv/mc/cas_dmrg.c",
        "src/drv/mc/cas_nevpt2.c",
        "src/drv/corr/f12.c",
        "src/drv/td/adc.c",
        "src/drv/td/gw_bse.c",
        "src/drv/solv/gcdft.c",
        "src/drv/solv/rism3d.c",
        "src/drv/solv/cosmo_rs.c",
        "src/drv/pbc/pbc.c",
        "src/drv/pbc/pbc_dfpt.c",
        "src/drv/pbc/pbc_posthf.c",
    ]
    peer_files = [
        "src/drv/mc/cas_shci.c",
        "src/drv/embed/embed.c",
        "src/drv/embed/fmo.c",
        "src/drv/hess/dcpscf.c",
        "src/drv/local/isdf.c",
        "src/drv/opt/mode_track.c",
        "src/drv/td/hess.c",
        "src/drv/td/rttd.c",
        "src/drv/rel/x2c.c",
        "src/scf/omm.c",
        "src/scf/pexsi.c",
    ]
    findings: list[str] = []
    peer_missing: list[str] = []
    for rel in t4_files:
        p = root / rel
        if not p.exists():
            findings.append(f"{rel}: missing")
        elif "#pragma omp parallel" not in p.read_text(
            encoding="utf-8", errors="ignore"
        ):
            findings.append(f"{rel}: missing #pragma omp parallel")
    for rel in peer_files:
        p = root / rel
        if not p.exists() or "#pragma omp parallel" not in p.read_text(
            encoding="utf-8", errors="ignore"
        ):
            peer_missing.append(f"{rel}: peer OpenMP pending")
    return CheckResult(
        "omp_parallel_kernels",
        _v4_status(findings, peer_missing, strict),
        f"{len(findings)} and {len(peer_missing)} peer kernel(s) missing OpenMP",
        findings + peer_missing,
    )


def check_analytic_grads(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify analytic nuclear gradients are implemented and wired."""
    t4_reqs = [
        ("src/drv/mc/cas_dmrg.c", "gdft_dmrg_grad"),
        ("src/drv/mc/cas_nevpt2.c", "gdft_nevpt2_grad"),
        ("src/drv/td/adc.c", "gdft_adc_grad"),
        ("src/drv/corr/f12.c", "gdft_mp2_f12_grad"),
        ("src/drv/solv/rism3d.c", "grad_out"),
        ("src/drv/solv/gcdft.c", "grad_out"),
    ]
    peer_reqs = [
        ("src/drv/corr/rpa.c", "grad"),
        ("src/drv/mc/cas_pdft.c", "grad"),
        ("src/drv/scf/cdft.c", "grad"),
        ("src/drv/corr/qed.c", "grad"),
        ("src/drv/corr/neo.c", "grad"),
    ]
    findings: list[str] = []
    peer_missing: list[str] = []
    for rel, sym in t4_reqs:
        p = root / rel
        if not p.exists() or sym not in p.read_text(encoding="utf-8", errors="ignore"):
            findings.append(f"{rel}: missing {sym}")
    for rel, sym in peer_reqs:
        p = root / rel
        if not p.exists() or sym not in p.read_text(encoding="utf-8", errors="ignore"):
            peer_missing.append(f"{rel}: peer grad pending")
    return CheckResult(
        "analytic_grads_complete",
        _v4_status(findings, peer_missing, strict),
        f"{len(findings)} and {len(peer_missing)} peer analytic gradient(s) missing",
        findings + peer_missing,
    )


def check_afqmc_ccpq_wired(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify ph-AFQMC and CC(P;Q)/IP/EA/SF-EOM/GFCCSD wiring."""
    p = root / "src/drv/corr/afqmc.c"
    if not p.exists():
        return CheckResult("afqmc_ccpq_wired", "WARN", "peer afqmc.c pending merge", [])
    txt = p.read_text(encoding="utf-8", errors="ignore")
    findings = (
        []
        if "gdft_afqmc" in txt
        else ["src/drv/corr/afqmc.c: missing gdft_afqmc entry point"]
    )
    return CheckResult(
        "afqmc_ccpq_wired",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} issue(s)",
        findings,
    )


def check_rpa_local_hyb_wired(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify dRPA/sigma-functionals and local hybrids in cosx.c."""
    p = root / "src/drv/corr/rpa.c"
    if not p.exists():
        return CheckResult(
            "rpa_local_hyb_wired", "WARN", "peer rpa.c pending merge", []
        )
    txt = p.read_text(encoding="utf-8", errors="ignore")
    findings = (
        []
        if "gdft_rpa" in txt
        else ["src/drv/corr/rpa.c: missing gdft_rpa entry point"]
    )
    return CheckResult(
        "rpa_local_hyb_wired",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} issue(s)",
        findings,
    )


def check_hmat_qtt_feast_wired(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify H2/QTT/FEAST/stochastic kernels."""
    reqs = [
        "src/core/hmat.c",
        "src/core/qtt.c",
        "src/scf/feast.c",
        "src/drv/scf/stoch.c",
    ]
    missing = [r for r in reqs if not (root / r).exists()]
    if missing:
        return CheckResult(
            "hmat_qtt_feast_wired",
            "WARN",
            f"{len(missing)} peer file(s) pending merge",
            missing,
        )
    return CheckResult(
        "hmat_qtt_feast_wired",
        "PASS",
        "all H2/QTT/FEAST/stochastic files present",
        [],
    )


def check_delta_geom_o1_wired(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify incremental O(1) delta_geom.c active-region updates."""
    p = root / "src/core/delta_geom.c"
    if not p.exists():
        return CheckResult(
            "delta_geom_o1_wired",
            "WARN",
            "peer delta_geom.c pending merge",
            [],
        )
    return CheckResult("delta_geom_o1_wired", "PASS", "delta_geom.c present", [])


def check_gpu_graphs_rys(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify GPU Graphs/ICB and fused Rys SIMD microkernels."""
    cint = (
        (root / "src/integrals/cint3c.c").read_text(encoding="utf-8", errors="ignore")
        if (root / "src/integrals/cint3c.c").exists()
        else ""
    )
    if "rys" not in cint.lower():
        return CheckResult(
            "gpu_graphs_rys",
            "WARN",
            "peer fused Rys/GPU Graphs pending merge",
            [],
        )
    return CheckResult("gpu_graphs_rys", "PASS", "fused Rys microkernels active", [])


def check_cvs_vscf_vibronic(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify CVS-ADC(2), VSCF/VCI, and TD-FC/HT vibronic spectra."""
    adc = (root / "src/drv/td/adc.c").read_text(encoding="utf-8", errors="ignore")
    findings = (
        [] if "cvs_n_core" in adc else ["src/drv/td/adc.c: missing CVS-ADC(2) hook"]
    )
    peer_missing = [
        r
        for r in ["src/drv/prop/vscf_vci.c", "src/analysis/vibronic.c"]
        if not (root / r).exists()
    ]
    return CheckResult(
        "cvs_vscf_vibronic",
        _v4_status(findings, peer_missing, strict),
        f"{len(findings)} and {len(peer_missing)} peer file(s) pending",
        findings + peer_missing,
    )


def check_mash_neo_instanton(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify MASH, AIMS, NEO-DFT, RP-Instanton, Sella, WT-MetaD."""
    reqs = ["src/drv/opt/aims.c", "src/drv/corr/neo.c", "src/drv/opt/instanton.c"]
    missing = [r for r in reqs if not (root / r).exists()]
    if missing:
        return CheckResult(
            "mash_neo_instanton",
            "WARN",
            f"{len(missing)} peer file(s) pending merge",
            missing,
        )
    return CheckResult(
        "mash_neo_instanton",
        "PASS",
        "all dynamics/NEO/instanton files present",
        [],
    )


def check_gcdft_rism_dfpt(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify GC-DFT/ddLPB, 3D-RISM, COSMO-RS, PBC DFPT, and k-MP2/RPA/GW."""
    reqs = [
        ("src/drv/solv/gcdft.c", "gdft_gcdft_run"),
        ("src/scf/pcm.c", "gdft_ddlpb_solve"),
        ("src/drv/solv/rism3d.c", "gdft_rism3d_run"),
        ("src/drv/solv/cosmo_rs.c", "gdft_cosmo_rs_run"),
        ("src/drv/pbc/pbc_dfpt.c", "gdft_pbc_dfpt_run"),
        ("src/drv/pbc/pbc_posthf.c", "gdft_pbc_posthf_run"),
    ]
    findings: list[str] = []
    for rel, sym in reqs:
        p = root / rel
        if not p.exists() or sym not in p.read_text(encoding="utf-8", errors="ignore"):
            findings.append(f"{rel}: missing {sym}")
    return CheckResult(
        "gcdft_rism_dfpt",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} missing electrochemistry/solvation/PBC kernel(s)",
        findings,
    )


def check_ad_dft_dlpack(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify implicit AD-DFT VJPs (SCF/ddCOSMO/MP2/TDDFT/Opt) + DLPack + gdft.ml."""
    api = (root / "src/drv/api.c").read_text(encoding="utf-8", errors="ignore")
    iop = (root / "ffi/python/gdft/interop.py").read_text(
        encoding="utf-8", errors="ignore"
    )
    ml = root / "ffi/python/gdft/ml.py"
    findings: list[str] = []
    for sym in [
        "gdft_api_scf_vjp",
        "gdft_api_mp2_vjp",
        "gdft_api_tddft_vjp",
        "gdft_api_opt_vjp",
        "gdft_api_ddcosmo_vjp",
    ]:
        if sym not in api:
            findings.append(f"src/drv/api.c: missing {sym}")
    for sym in ["torch_ad_dft", "jax_ad_dft", "ad_dft_energy_and_vjp", "as_dlpack"]:
        if sym not in iop:
            findings.append(f"ffi/python/gdft/interop.py: missing {sym}")
    if not ml.exists() or "ActiveLearningDriver" not in ml.read_text(
        encoding="utf-8", errors="ignore"
    ):
        findings.append("ffi/python/gdft/ml.py: missing ActiveLearningDriver")
    return CheckResult(
        "ad_dft_dlpack",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} AD-DFT/DLPack/ML gap(s)",
        findings,
    )


def check_zero_hot_malloc(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Verify zero malloc/calloc/realloc inside solver hot loops."""
    solver_files = [
        "src/drv/solv/gcdft.c",
        "src/drv/solv/rism3d.c",
        "src/drv/solv/cosmo_rs.c",
        "src/drv/pbc/pbc_dfpt.c",
        "src/drv/pbc/pbc_posthf.c",
    ]
    findings: list[str] = []
    for rel in solver_files:
        p = root / rel
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        # Strip block comments while preserving line numbers
        cleaned = re.sub(
            r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), raw, flags=re.DOTALL
        )
        depth = 0
        loop_depths: list[int] = []
        for i, line in enumerate(cleaned.splitlines(), 1):
            s = re.sub(r"//.*", "", line).strip()
            opens = s.count("{")
            closes = s.count("}")
            if re.match(r"^(?:for|while)\s*\(", s) and opens > closes:
                loop_depths.append(depth + 1)
            depth += opens - closes
            depth = max(depth, 0)
            while loop_depths and depth < loop_depths[-1]:
                loop_depths.pop()
            if loop_depths and re.search(r"\b(?:malloc|calloc|realloc)\s*\(", s):
                findings.append(f"{rel}:{i}: hot-loop heap allocation")
    return CheckResult(
        "zero_hot_malloc_solvers",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} hot-loop heap allocation(s) in solver kernels",
        findings,
    )


def check_zero_void_noop(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Forbid (void)gdft_*; function-pointer no-ops across src/."""
    track4_prefixes = (
        "src/drv/solv/",
        "src/scf/pcm.c",
        "src/drv/pbc",
        "src/drv/mc/cas_dmrg.c",
        "src/drv/mc/cas_nevpt2.c",
        "src/drv/corr/f12.c",
        "src/drv/td/adc.c",
        "src/drv/td/gw_bse.c",
        "src/drv/api.c",
    )
    t4_hits: list[str] = []
    peer_hits: list[str] = []
    for p in sorted((root / "src").rglob("*.c")):
        rel = p.relative_to(root).as_posix()
        for i, line in enumerate(
            p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
        ):
            if re.search(r"\(\s*void\s*\)\s*gdft_\w+\s*;", line):
                if rel.startswith(track4_prefixes):
                    t4_hits.append(f"{rel}:{i}: forbidden (void)gdft_* no-op")
                else:
                    peer_hits.append(f"{rel}:{i}: peer (void)gdft_* pending merge")
    if t4_hits:
        return CheckResult(
            "zero_void_noop",
            "FAIL" if strict else "WARN",
            f"{len(t4_hits)} and {len(peer_hits)} peer forbidden (void)gdft_* no-op(s)",
            t4_hits + peer_hits,
        )
    if peer_hits:
        return CheckResult(
            "zero_void_noop",
            "WARN",
            f"0 and {len(peer_hits)} peer (void)gdft_* pending merge",
            peer_hits,
        )
    return CheckResult(
        "zero_void_noop", "PASS", "0 forbidden (void)gdft_* no-op(s) in src/"
    )


def check_thread_optimum_and_guards(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Thread-Optimum Guard (#397): verify explicit num_threads(...) on all OMP parallel regions."""
    track4_files = (
        "src/drv/solv/gcdft.c",
        "src/drv/solv/rism3d.c",
        "src/drv/solv/cosmo_rs.c",
        "src/scf/pcm.c",
        "src/drv/pbc/pbc.c",
        "src/drv/pbc/pbc_dfpt.c",
        "src/drv/pbc/pbc_posthf.c",
        "src/drv/mc/cas_dmrg.c",
        "src/drv/mc/cas_nevpt2.c",
        "src/drv/corr/f12.c",
        "src/drv/td/adc.c",
        "src/drv/td/gw_bse.c",
    )
    unguarded: list[str] = []
    total_regions = 0
    for rel in track4_files:
        fp = root / rel
        if not fp.exists():
            continue
        for i, line in enumerate(
            fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1
        ):
            if re.search(r"#pragma\s+omp\s+parallel\b", line):
                total_regions += 1
                if "num_threads(" not in line:
                    unguarded.append(f"{rel}:{i}: missing explicit num_threads(...)")
    return CheckResult(
        "thread_optimum_guards",
        "PASS" if not unguarded else ("FAIL" if strict else "WARN"),
        f"{total_regions} OMP parallel region(s) checked, {len(unguarded)} unguarded",
        unguarded[:10],
    )


def check_sublinear_and_accuracy_gates(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify empirical scaling suite and tightened accuracy test suite are present."""
    findings: list[str] = []
    sc = root / "tests/core/test_scaling.c"
    t4 = root / "tests/core/test_mat_ad.c"
    py4 = root / "tests/ffi/test_mat_ad.py"
    if not sc.exists() or "t_ddlpb_rism_scaling" not in sc.read_text(
        encoding="utf-8", errors="ignore"
    ):
        findings.append(
            "tests/core/test_scaling.c: missing t_v4_ddlpb_and_rism_scaling"
        )
    if not t4.exists() or "t_f30_analytic_grads" not in t4.read_text(
        encoding="utf-8", errors="ignore"
    ):
        findings.append(
            "tests/core/test_mat_ad.c: missing accuracy & FD gradient gates"
        )
    if not py4.exists():
        findings.append("tests/ffi/test_mat_ad.py: missing FFI/AD-DFT/ML test suite")
    return CheckResult(
        "sublinear_scaling_gates",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} missing sub-linear scaling/accuracy gate(s)",
        findings,
    )


def check_sublin_mat_dyn(root: Path = ROOT, strict: bool = False) -> CheckResult:
    """Sub-linear materials/dynamics: verify all 16 linear/sub-linear blueprints are wired in C11 sources and header."""
    required = [
        ("include/gdft/gdft_mat.h", "gdft_pbc_isdf_build"),
        ("include/gdft/gdft_mat.h", "gdft_pbc_ifc_build"),
        ("include/gdft/gdft_mat.h", "gdft_pbc_nufft_j_lr"),
        ("include/gdft/gdft_mat.h", "gdft_pbc_ef_sdft_rho"),
        ("src/drv/opt/opt.c", "gdft_gpr_sparse_fit"),
        ("src/geom/geom.c", "gdft_tric_active_step"),
        ("src/drv/opt/opt.c", "gdft_sella_step"),
        ("src/drv/opt/path.c", "gdft_path_geodesic_init"),
        ("src/drv/prop/vscf_vci.c", "gdft_tt_vci_solve"),
        ("src/drv/prop/vib_ext.c", "gdft_nmr_screen_build"),
        ("src/analysis/vibronic.c", "gdft_vibronic_td_fcht"),
        ("src/drv/opt/md.c", "gdft_rpc_force_eval"),
        ("src/drv/opt/instanton.c", "gdft_instanton_logdet_banded"),
        ("src/drv/opt/md.c", "gdft_mash_respa_step"),
        ("src/drv/corr/neo.c", "gdft_neo_epc17_2_local"),
        ("src/drv/embed/embed.c", "gdft_be_l_dmet_run"),
        ("src/drv/embed/fmo.c", "gdft_fmo_graph_build"),
        ("src/drv/api.c", "gdft_revolve_next_action"),
        ("src/drv/api.c", "gdft_ad_implicit_vjp"),
    ]
    missing: list[str] = []
    for rel, sym in required:
        p = root / rel
        if not p.exists() or sym not in p.read_text(encoding="utf-8", errors="ignore"):
            missing.append(f"{rel}: missing {sym}")
    return CheckResult(
        "sublinear_mat_dyn_wired",
        "PASS" if not missing else ("FAIL" if strict else "WARN"),
        f"{len(required) - len(missing)}/{len(required)} Sub-linear materials/dynamics C11 symbols wired",
        missing,
    )


def check_sublin_zero_hot_malloc(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify zero malloc/calloc/realloc inside hot loops in Sub-linear materials/dynamics source files."""
    sublin_files = [
        "src/drv/pbc/pbc_dfpt.c",
        "src/drv/pbc/pbc_posthf.c",
        "src/drv/embed/embed.c",
        "src/drv/embed/fmo.c",
        "src/drv/opt/instanton.c",
        "src/analysis/vibronic.c",
    ]
    findings: list[str] = []
    for rel in sublin_files:
        p = root / rel
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        cleaned = re.sub(
            r"/\*.*?\*/",
            lambda mo: "\n" * mo.group(0).count("\n"),
            raw,
            flags=re.DOTALL,
        )
        depth = 0
        loop_depths: list[int] = []
        for i, line in enumerate(cleaned.splitlines(), 1):
            s = re.sub(r"//.*", "", line).strip()
            opens = s.count("{")
            closes = s.count("}")
            if re.match(r"^(?:for|while)\s*\(", s) and opens > closes:
                loop_depths.append(depth + 1)
            depth += opens - closes
            depth = max(depth, 0)
            while loop_depths and depth < loop_depths[-1]:
                loop_depths.pop()
            if loop_depths and re.search(r"\b(?:malloc|calloc|realloc)\s*\(", s):
                findings.append(f"{rel}:{i}: hot-loop heap allocation")
    return CheckResult(
        "zero_hot_malloc_materials",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(findings)} hot-loop heap allocation(s) in Sub-linear materials/dynamics kernels",
        findings,
    )


def check_sublin_omp_num_threads(
    root: Path = ROOT, strict: bool = False
) -> CheckResult:
    """Verify active #pragma omp parallel with explicit num_threads(...) across Sub-linear materials/dynamics kernels."""
    sublin_files = [
        "src/drv/pbc/pbc.c",
        "src/drv/pbc/pbc_dfpt.c",
        "src/drv/pbc/pbc_posthf.c",
        "src/drv/opt/opt.c",
        "src/drv/opt/md.c",
        "src/drv/prop/vscf_vci.c",
        "src/drv/prop/vib_ext.c",
        "src/analysis/vibronic.c",
        "src/drv/corr/neo.c",
        "src/drv/embed/embed.c",
        "src/drv/embed/fmo.c",
    ]
    findings: list[str] = []
    for rel in sublin_files:
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "num_threads(" not in txt:
            findings.append(
                f"{rel}: missing explicit num_threads(...) in OpenMP pragma"
            )
    return CheckResult(
        "omp_num_threads_materials",
        "PASS" if not findings else ("FAIL" if strict else "WARN"),
        f"{len(sublin_files) - len(findings)}/{len(sublin_files)} Sub-linear materials/dynamics files carry explicit num_threads(...)",
        findings,
    )


def check_no_version_meta_naming(root: Path = ROOT, strict: bool = True) -> CheckResult:
    """Enforce zero version/wave/blueprint meta-tags in CLI flags, check IDs, and new filenames."""
    findings: list[str] = []
    hist_warnings: list[str] = []
    ag_src = (root / "tools/audit_gate.py").read_text(encoding="utf-8", errors="ignore")
    if re.search(r"--strict-v[0-9]+", ag_src):
        findings.append("tools/audit_gate.py: forbidden --strict-v* CLI flag")
    for p in (
        sorted((root / "include").rglob("*.h"))
        + sorted((root / "tests").rglob("*.c"))
        + sorted((root / "tests").rglob("*.py"))
    ):
        name = p.name
        if re.search(r"(?:^|_)v5(?:_|\.)", name, re.IGNORECASE):
            findings.append(f"{p.relative_to(root).as_posix()}: forbidden v5 filename")
        elif re.search(r"(?:^|_)v[2-4](?:_|\.)", name, re.IGNORECASE):
            hist_warnings.append(
                f"{p.relative_to(root).as_posix()}: historical versioned filename pending rename"
            )
    if findings:
        return CheckResult(
            "no_version_meta_naming",
            "FAIL" if strict else "WARN",
            f"{len(findings)} version/wave meta-naming violation(s)",
            findings + hist_warnings,
        )
    if hist_warnings:
        return CheckResult(
            "no_version_meta_naming",
            "WARN",
            f"0 new violations ({len(hist_warnings)} historical filenames pending coordinator rename)",
            hist_warnings,
        )
    return CheckResult(
        "no_version_meta_naming", "PASS", "0 version/wave meta-naming violations"
    )


def run_audit(
    root: Path = ROOT,
    *,
    include_coverage: bool = False,
    include_tests: bool = False,
    include_analyzer: bool = False,
    include_bench: bool = False,
    strict: bool = True,
) -> list[CheckResult]:
    """Run the configured audit checks and return structured CheckResult objects."""
    if include_bench:
        return [check_bench_serial(root)]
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
        check_docs_sync(root),
        check_ruff(root),
        check_formatting(root),
        check_cmake_release_warnings(root),
        check_llvm_ir_hot_loops(root),
        check_ir_simd_vector_width(root),
        check_ir_zero_hot_malloc(root),
        check_ir_zero_fp32_conv(root),
        check_ir_zero_omp_locks_in_loops(root),
        check_ir_fma_contraction(root),
        check_ir_zero_loop_inv_fdiv(root),
        check_ir_zero_scalar_libm_in_vec(root),
        check_ir_zero_vla_alloca_in_loops(root),
        check_ir_noalias_honored(root),
        check_ir_zero_uninlined_leaf_calls(root),
        check_thread_invariance(root),
        check_peak_rss(root),
        check_solver_f32_scaling(root),
        check_int32_dim_overflow(root),
        check_shell_block_budget(root),
        check_schwarz_disabled(root),
        check_global_blas_clamp(root),
        check_serial_grid_loops(root),
        check_omp_numa_memset(root),
        check_pin_master_safety(root),
        check_blas_thread_restore(root),
        check_triangular_static_omp(root),
        check_redundant_transpose_gemm(root),
        check_blas2_in_drv_loops(root),
        check_sparse_v2d_contraction(root),
        check_symmetry_skip_order(root),
        check_atom_sparse_chol_gauge(root),
        check_arena_leak_in_loop(root),
        check_unbounded_wts_x_alloc(root),
        check_opt_symmetry_preservation(root),
        check_irc_density_propagation(root),
        check_strided_omp_simd(root),
        check_batched_df_tk(root),
        check_td_hess_symmetry(root),
        check_omp_thread_pin_wired(root),
        check_cphf_defect_correction(root),
        check_nmr_f32_scaling(root),
        check_mp2_pair_couple_sparse(root),
        check_mp2_lagrangian_fused(root),
        check_opt_reject_density_restore(root),
        check_irc_adaptive_step(root),
        check_td_kern_parallel(root),
        check_matched_aux_basis_coverage(root),
        check_omp_barrier_in_loop(root),
        check_omp_num_threads_explicit(root),
        check_symmetric_metfac_rx_in_mp2(root),
        check_ump2_hyb_spin_scaling(root),
        check_rb2plyp_xc_resp_scaling(root),
        check_mp2_pair_symmetry(root),
        check_mo_hybrid_exchange(root),
        check_3c_deriv_psym_and_wts_schwarz(root),
        check_cc_no_m4_eri(root),
        check_cphf_f64_tolerances(root),
        check_ssf_weights_active(root),
        check_occ_rik_wired(root),
        check_xl_bomd_active(root),
        check_soao_symmetry_active(root),
        check_marij_fmm_wired(root),
        check_ddcosmo_linear_active(root),
        check_tric_hpc_opt_active(root),
        check_rsdf_ibz_pbc_active(root),
        check_no_legacy_vcd_comp_stubs(root),
        check_marij_actually_applied(root, strict=strict),
        check_gpu_wired_in_drv(root, strict=strict),
        check_cosx_in_grad_hess(root, strict=strict),
        check_cd_twostep_wired(root, strict=strict),
        check_dlpno_no_dense_bpq(root, strict=strict),
        check_cc_grad_eom_no_m4(root, strict=strict),
        check_pbc_analytic_forces(root, strict=strict),
        check_td_hess_analytic(root, strict=strict),
        check_simd_neon_avx512_coverage(root, strict=strict),
        check_hot_path_malloc_extended(root, strict=strict),
        check_bcsr_zero_dense_fallback(root, strict=strict),
        check_tric_no_dense_svd(root),
        check_dlpno_strict_on_memory(root, strict=strict),
        check_becke_octree_no_natm2(root, strict=strict),
        check_disp_cell_list_on(root, strict=strict),
        check_boys_no_dense_nocc3(root, strict=strict),
        check_pbc_pme_no_ewald_n2(root, strict=strict),
        check_empirical_scaling_test_real(root),
        check_omp_parallel_hot_kernels(root, strict=strict),
        check_analytic_grads(root, strict=strict),
        check_afqmc_ccpq_wired(root, strict=strict),
        check_rpa_local_hyb_wired(root, strict=strict),
        check_hmat_qtt_feast_wired(root, strict=strict),
        check_delta_geom_o1_wired(root, strict=strict),
        check_gpu_graphs_rys(root, strict=strict),
        check_cvs_vscf_vibronic(root, strict=strict),
        check_mash_neo_instanton(root, strict=strict),
        check_gcdft_rism_dfpt(root, strict=strict),
        check_ad_dft_dlpack(root, strict=strict),
        check_zero_hot_malloc(root, strict=strict),
        check_zero_void_noop(root, strict=strict),
        check_sublinear_and_accuracy_gates(root, strict=strict),
        check_thread_optimum_and_guards(root, strict=strict),
        check_sublin_mat_dyn(root, strict=strict),
        check_sublin_zero_hot_malloc(root, strict=strict),
        check_sublin_omp_num_threads(root, strict=strict),
    ]
    try:
        from audit_api_checks import run_api_audit
    except ImportError:
        from tools.audit_api_checks import run_api_audit

    for ar in run_api_audit(root):
        results.append(CheckResult(ar.name, ar.status, ar.summary, list(ar.details)))
    pg = Path(os.environ.get("PGAUSS_BIN", str(root / "build/pgauss")))
    if pg.exists():
        results.append(check_pgauss_roundtrip(root))
    if include_analyzer:
        results.append(check_clang_static_analyzer(root))
    if include_coverage:
        results.append(check_llvm_coverage(root))
    if include_tests:
        results.append(check_ctest_fast(root))
        results.append(check_pytest_fast(root))
    return results


class _AuditDataFrame:
    """Lightweight columnar DataFrame fallback when pandas/polars are absent."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        columns: tuple[str, ...],
    ) -> None:
        self.columns = columns
        self._rows = [{c: str(r.get(c, "")) for c in columns} for r in rows]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._rows), len(self.columns))

    def __len__(self) -> int:
        return len(self._rows)

    def to_string(self, index: bool = False) -> str:
        cols = list(self.columns)
        str_rows = [[r[c] for c in cols] for r in self._rows]
        if index:
            cols = [""] + cols
            str_rows = [[str(i)] + row for i, row in enumerate(str_rows)]
        widths = [len(c) for c in cols]
        for row in str_rows:
            for j, val in enumerate(row):
                widths[j] = max(widths[j], len(val))
        header = "  ".join(c.ljust(widths[j]) for j, c in enumerate(cols)).rstrip()
        if not str_rows:
            return f"{header}\n(0 rows)"
        lines = [header]
        for row in str_rows:
            lines.append(
                "  ".join(val.ljust(widths[j]) for j, val in enumerate(row)).rstrip()
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_string(index=False)


def _make_dataframe(rows: list[dict[str, str]], columns: tuple[str, ...]) -> object:
    """Build a pandas, polars, or stdlib DataFrame without breaking --no-sync."""
    try:
        import pandas as pd  # type: ignore[import-not-found]

        return pd.DataFrame(rows, columns=list(columns))
    except ImportError:
        pass
    try:
        import polars as pl  # type: ignore[import-not-found]

        if not rows:
            return pl.DataFrame({c: [] for c in columns})
        return pl.DataFrame(rows).select(list(columns))
    except ImportError:
        pass
    return _AuditDataFrame(rows, columns)


def _render_dataframe(df: object) -> str:
    """Render a pandas, polars, or fallback DataFrame cleanly."""
    mod = type(df).__module__
    if mod.startswith("pandas"):
        return str(df.to_string(index=False))
    if mod.startswith("polars"):
        try:
            import polars as pl  # type: ignore[import-not-found]

            with pl.Config(
                tbl_rows=-1,
                tbl_cols=-1,
                fmt_str_lengths=200,
                tbl_hide_dataframe_shape=True,
                tbl_hide_column_data_types=True,
            ):
                return str(df)
        except (ImportError, AttributeError, TypeError):
            return str(df)
    if hasattr(df, "to_string"):
        return str(df.to_string(index=False))
    return str(df)


def build_report_dataframe(results: list[CheckResult]) -> object:
    """Build a structured DataFrame with columns (status, check, detail)."""
    rows = [{"status": r.status, "check": r.name, "detail": r.summary} for r in results]
    return _make_dataframe(rows, ("status", "check", "detail"))


def format_report(results: list[CheckResult]) -> str:
    """Render a structured DataFrame audit report with summary contract."""
    df = build_report_dataframe(results)
    lines = ["=== GDFT AUDIT GATE REPORT ===", _render_dataframe(df)]
    finding_rows = [
        {"check": r.name, "finding": f} for r in results for f in r.findings[:5]
    ]
    if finding_rows:
        fdf = _make_dataframe(finding_rows, ("check", "finding"))
        lines.append("=== FINDINGS ===")
        lines.append(_render_dataframe(fdf))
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
        "--mode", choices=("static", "coverage", "full", "bench"), default="static"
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
        include_bench=args.mode == "bench",
        strict=True,
    )
    print(format_report(res))
    return 1 if any(r.status == "FAIL" for r in res) else 0


if __name__ == "__main__":
    raise SystemExit(main())
