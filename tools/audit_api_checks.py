"""Static audit checks for libgdft's orthogonal C API, G16 FFI, and PySCF-mirrored Python package."""

from __future__ import annotations

import pathlib as P
import re
import sys
from dataclasses import dataclass

ROOT = P.Path(__file__).resolve().parents[1]


@dataclass
class CheckResult:
    name: str
    status: str
    summary: str
    details: list[str]


def check_no_legacy_shims(root: P.Path = ROOT) -> CheckResult:
    """Verify purged legacy Python API shims (run_raw, top-level eval_gjf_mem) do not reappear."""
    init_p = root / "ffi/python/gdft/__init__.py"
    txt = init_p.read_text(errors="ignore")
    bad = [
        s
        for s in ("def run_raw", "def eval_gjf_mem", '"run_raw"', '"eval_gjf_mem"')
        if s in txt
    ]
    status = "PASS" if not bad else "FAIL"
    return CheckResult(
        "api_no_legacy_shims",
        status,
        f"{len(bad)} legacy shim hit(s) in __init__.py",
        bad,
    )


def check_no_python_hot_loops(root: P.Path = ROOT) -> CheckResult:
    """Ensure ffi/python/gdft/ contains no triple-nested numerical loops (all numerics live in C)."""
    pkg = root / "ffi/python/gdft"
    hits: list[str] = []
    for p in sorted(pkg.glob("*.py")):
        if p.name in ("_ffi.py", "_gen.py"):
            continue
        lines = p.read_text(errors="ignore").splitlines()
        indents: list[int] = []
        for idx, line in enumerate(lines, 1):
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            ind = len(line) - len(stripped)
            while indents and ind <= indents[-1]:
                indents.pop()
            if stripped.startswith(("for ", "while ")):
                indents.append(ind)
                if len(indents) >= 3:
                    hits.append(
                        f"{p.relative_to(root)}:{idx}: depth-{len(indents)} loop"
                    )
    status = "PASS" if not hits else "FAIL"
    return CheckResult(
        "api_no_python_hot_loops",
        status,
        f"{len(hits)} deep Python loop(s) in ffi/python/gdft",
        hits,
    )


def check_c_exec_validation(root: P.Path = ROOT) -> CheckResult:
    """Verify every public gdft_exec_* and g16_*_mem entry point validates inputs upfront."""
    src = (root / "app/g16/api_exec.c").read_text(errors="ignore")
    fn_pat = re.compile(
        r"^int\s+((?:gdft_exec|g16_(?:parse|run_gjf))_\w+)\s*\([^)]*\)\s*\{",
        re.MULTILINE,
    )
    matches = list(fn_pat.finditer(src))
    missing: list[str] = []
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(src)
        body = src[start:end]
        if not any(
            tok in body for tok in ("gdft_validate_", "g16_parse_mem", "gjf_next")
        ):
            missing.append(f"{name}: missing upfront validation call")
    status = "PASS" if (matches and not missing) else "FAIL"
    return CheckResult(
        "api_c_exec_validation",
        status,
        f"{len(matches) - len(missing)}/{len(matches)} C API entry points validated upfront",
        missing,
    )


def check_ffi_exports_complete(root: P.Path = ROOT) -> CheckResult:
    """Verify _ffi.py exports all required orthogonal C API and G16 C API symbols."""
    ffi_txt = (root / "ffi/python/gdft/_ffi.py").read_text(errors="ignore")
    required = [
        "gdft_validate_mol",
        "gdft_validate_scf",
        "gdft_validate_workflow",
        "gdft_exec_scf",
        "gdft_exec_grad",
        "gdft_exec_hess",
        "gdft_exec_mp2",
        "gdft_exec_cc",
        "gdft_exec_td",
        "gdft_exec_cas",
        "gdft_exec_opt",
        "gdft_exec_irc",
        "gdft_exec_scan",
        "gdft_exec_stab",
        "gdft_exec_prop",
        "gdft_exec_workflow",
        "g16_parse_mem",
        "g16_run_gjf_mem",
    ]
    missing = [s for s in required if s not in ffi_txt]
    status = "PASS" if not missing else "FAIL"
    return CheckResult(
        "api_ffi_exports",
        status,
        f"{len(required) - len(missing)}/{len(required)} required FFI symbols present",
        missing,
    )


def check_api_docs_hygiene(root: P.Path = ROOT) -> CheckResult:
    """Verify API/G16 docs and user guides contain no stale run_raw refs and no prose arrow chars."""
    docs = [
        root / "docs/api.md",
        root / "docs/g16.md",
        root / "docs/guides/getting-started.md",
        root / "docs/guides/running-jobs.md",
        root / "docs/guides/advanced-methods.md",
    ]
    issues: list[str] = []
    for p in docs:
        if not p.exists():
            issues.append(f"missing doc: {p.relative_to(root)}")
            continue
        in_code = False
        for idx, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if not in_code:
                if "run_raw" in line:
                    issues.append(
                        f"{p.relative_to(root)}:{idx}: stale reference to purged run_raw"
                    )
                if " -> " in re.sub(r"`[^`]*`", "", line):
                    issues.append(f"{p.relative_to(root)}:{idx}: prose contains '->'")
    status = "PASS" if not issues else "FAIL"
    return CheckResult(
        "api_docs_hygiene", status, f"{len(issues)} doc hygiene issue(s)", issues[:20]
    )


def run_api_audit(root: P.Path = ROOT) -> list[CheckResult]:
    return [
        check_no_legacy_shims(root),
        check_no_python_hot_loops(root),
        check_c_exec_validation(root),
        check_ffi_exports_complete(root),
        check_api_docs_hygiene(root),
    ]


def main() -> int:
    results = run_api_audit(ROOT)
    nfail = 0
    for r in results:
        print(f"[{r.status}] {r.name:28s} {r.summary}")
        for d in r.details:
            print(f"    - {d}")
        if r.status == "FAIL":
            nfail += 1
    print(
        f"=== API AUDIT SUMMARY: {len(results) - nfail} PASS, {nfail} FAIL (total {len(results)}) ==="
    )
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
